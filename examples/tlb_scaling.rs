//! Measures CUDA VMM control-plane latency, TLB shootdown scaling, and memory bandwidth
//! across 1..2048 active 2 MiB pages (up to 4 GiB) and 1..16 concurrent tenant reservations.
//!
//! Writes CSV to stdout and progress to stderr:
//!   cargo run --release --features cuda --example tlb_scaling > tlb_scaling.csv

use cudarc::driver::sys;
use std::ffi::CString;
use std::time::Instant;

const PTX_KERNELS: &str = r#".version 7.0
.target sm_75
.address_size 64

.visible .entry touch_probe_and_sample(
    .param .u64 probe_ptr,
    .param .u64 page_ptrs,
    .param .u32 num_pages,
    .param .u64 out_sink
)
{
    .reg .u32 %r_tid, %npg, %idx, %val, %acc;
    .reg .u64 %probe, %ptrs, %sink, %off, %pbase, %addr;

    ld.param.u64 %probe, [probe_ptr];
    ld.param.u64 %ptrs, [page_ptrs];
    ld.param.u32 %npg, [num_pages];
    ld.param.u64 %sink, [out_sink];
    mov.u32 %r_tid, %tid.x;

    mul.wide.u32 %off, %r_tid, 4096;
    add.u64 %addr, %probe, %off;
    ld.global.u32 %acc, [%addr];
    add.u32 %val, %acc, 1;
    st.global.u32 [%addr], %val;

    rem.u32 %idx, %r_tid, %npg;
    mul.wide.u32 %off, %idx, 8;
    add.u64 %addr, %ptrs, %off;
    ld.global.u64 %pbase, [%addr];
    ld.global.u32 %val, [%pbase];
    add.u32 %acc, %acc, %val;

    mul.wide.u32 %off, %r_tid, 4;
    add.u64 %addr, %sink, %off;
    st.global.u32 [%addr], %acc;
    ret;
}

.visible .entry stream_read_pages(
    .param .u64 page_ptrs,
    .param .u32 num_pages,
    .param .u32 vec4_per_page,
    .param .u64 out_sink
)
{
    .reg .u32 %r_tid, %r_ntid, %r_bid, %npg, %pidx, %vcount, %i, %a, %b, %c, %d, %acc, %gidx;
    .reg .u64 %ptrs, %sink, %poff, %pbase, %addr, %boff;
    .reg .pred %p;

    ld.param.u64 %ptrs, [page_ptrs];
    ld.param.u32 %npg, [num_pages];
    ld.param.u32 %vcount, [vec4_per_page];
    ld.param.u64 %sink, [out_sink];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_bid, %ctaid.x;

    rem.u32 %pidx, %r_bid, %npg;
    mul.wide.u32 %poff, %pidx, 8;
    add.u64 %addr, %ptrs, %poff;
    ld.global.u64 %pbase, [%addr];

    mov.u32 %acc, 0;
    mov.u32 %i, %r_tid;
LOOP:
    setp.ge.u32 %p, %i, %vcount;
    @%p bra DONE;
    mul.wide.u32 %boff, %i, 16;
    add.u64 %addr, %pbase, %boff;
    ld.global.v4.u32 {%a, %b, %c, %d}, [%addr];
    add.u32 %acc, %acc, %a;
    add.u32 %acc, %acc, %b;
    add.u32 %acc, %acc, %c;
    add.u32 %acc, %acc, %d;
    add.u32 %i, %i, %r_ntid;
    bra LOOP;
DONE:
    mad.lo.u32 %gidx, %r_bid, %r_ntid, %r_tid;
    mul.wide.u32 %poff, %gidx, 4;
    add.u64 %addr, %sink, %poff;
    st.global.u32 [%addr], %acc;
    ret;
}
"#;

fn check(res: sys::CUresult, ctx: &str) -> Result<(), String> {
    if res == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{ctx}: {res:?} (code={})", res as u32))
    }
}

fn alloc_prop(device: sys::CUdevice) -> sys::CUmemAllocationProp {
    // SAFETY: Zero initializes unused CUDA struct fields.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop
}

fn rw_access(device: sys::CUdevice) -> sys::CUmemAccessDesc {
    // SAFETY: Zero initializes unused CUDA struct fields.
    let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
    access.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access
}

struct Stats {
    median: f64,
    p99: f64,
}

fn summarize(samples: &mut [f64]) -> Stats {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    let median = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let p99_idx = ((n as f64) * 0.99).ceil() as usize;
    let p99 = samples[p99_idx.saturating_sub(1).min(n - 1)];
    Stats { median, p99 }
}

struct BenchEnv {
    device: sys::CUdevice,
    ctx: sys::CUcontext,
    page_bytes: usize,
    stream: sys::CUstream,
    ev_start: sys::CUevent,
    ev_end: sys::CUevent,
    module: sys::CUmodule,
    fn_touch: sys::CUfunction,
    fn_stream_read: sys::CUfunction,
    dtod_sink: sys::CUdeviceptr,
    read_sink: sys::CUdeviceptr,
    page_ptrs_dev: sys::CUdeviceptr,
}

impl BenchEnv {
    fn new(max_pages: usize) -> Result<Self, String> {
        // SAFETY: All CUDA handles and device buffers are owned by `BenchEnv` and freed in `Drop`.
        unsafe {
            check(sys::cuInit(0), "cuInit")?;
            let mut device = 0;
            check(sys::cuDeviceGet(&mut device, 0), "cuDeviceGet")?;
            let prop = alloc_prop(device);
            let mut page_bytes = 0;
            check(
                sys::cuMemGetAllocationGranularity(
                    &mut page_bytes,
                    &prop,
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                ),
                "cuMemGetAllocationGranularity",
            )?;
            let mut ctx = std::ptr::null_mut();
            check(sys::cuCtxCreate_v2(&mut ctx, 0, device), "cuCtxCreate_v2")?;

            let mut stream = std::ptr::null_mut();
            check(
                sys::cuStreamCreate(
                    &mut stream,
                    sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                ),
                "cuStreamCreate",
            )?;
            let mut ev_start = std::ptr::null_mut();
            let mut ev_end = std::ptr::null_mut();
            check(sys::cuEventCreate(&mut ev_start, 0), "cuEventCreate(start)")?;
            check(sys::cuEventCreate(&mut ev_end, 0), "cuEventCreate(end)")?;

            let ptx = CString::new(PTX_KERNELS).unwrap();
            let mut module = std::ptr::null_mut();
            check(
                sys::cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            let mut fn_touch = std::ptr::null_mut();
            let mut fn_stream_read = std::ptr::null_mut();
            let s1 = CString::new("touch_probe_and_sample").unwrap();
            let s2 = CString::new("stream_read_pages").unwrap();
            check(
                sys::cuModuleGetFunction(&mut fn_touch, module, s1.as_ptr()),
                "get(touch)",
            )?;
            check(
                sys::cuModuleGetFunction(&mut fn_stream_read, module, s2.as_ptr()),
                "get(read)",
            )?;

            // 64 MiB DtoD sink exceeds L2 so large copies measure DRAM bandwidth.
            let mut dtod_sink = 0;
            check(
                sys::cuMemAlloc_v2(&mut dtod_sink, 32 * page_bytes),
                "alloc(dtod_sink)",
            )?;

            let mut read_sink = 0;
            check(
                sys::cuMemAlloc_v2(&mut read_sink, max_pages.max(64) * 256 * 4),
                "alloc(read_sink)",
            )?;

            let mut page_ptrs_dev = 0;
            check(
                sys::cuMemAlloc_v2(&mut page_ptrs_dev, max_pages * 8),
                "alloc(page_ptrs)",
            )?;

            Ok(Self {
                device,
                ctx,
                page_bytes,
                stream,
                ev_start,
                ev_end,
                module,
                fn_touch,
                fn_stream_read,
                dtod_sink,
                read_sink,
                page_ptrs_dev,
            })
        }
    }

    fn run_point(
        &self,
        sweep_name: &str,
        tenants: usize,
        pages_per_tenant: usize,
        warmup: usize,
        iters: usize,
        hot_tlb: bool,
    ) -> Result<(), String> {
        let total_pages = tenants * pages_per_tenant;
        let page = self.page_bytes;
        let prop = alloc_prop(self.device);
        let access = rw_access(self.device);

        let mut reservations = Vec::with_capacity(tenants);
        let mut bg_mappings = Vec::with_capacity(total_pages);
        let mut page_ptrs_host = Vec::with_capacity(total_pages);

        // SAFETY: All reservations, physical handles, and device pointers stay live across the timed loops and are released below.
        unsafe {
            // Reserve one VA range per tenant; tenant 0 includes one extra slot for the probe page.
            for t in 0..tenants {
                let bytes = (pages_per_tenant + usize::from(t == 0)) * page;
                let mut va = 0;
                check(sys::cuMemAddressReserve(&mut va, bytes, 0, 0, 0), "reserve")?;
                reservations.push((va, bytes));
            }

            // Map and touch all background pages.
            for (t, &(base_va, _)) in reservations.iter().enumerate() {
                for p in 0..pages_per_tenant {
                    let va = base_va + (p * page) as u64;
                    let mut h = 0;
                    check(sys::cuMemCreate(&mut h, page, &prop, 0), "create(bg)")?;
                    check(sys::cuMemMap(va, page, 0, h, 0), "map(bg)")?;
                    bg_mappings.push((va, h));
                    page_ptrs_host.push(va);
                }
                check(
                    sys::cuMemSetAccess(base_va, pages_per_tenant * page, &access, 1),
                    "access(bg)",
                )?;
                check(
                    sys::cuMemsetD8Async(
                        base_va,
                        ((t + 1) & 0xFF) as u8,
                        pages_per_tenant * page,
                        self.stream,
                    ),
                    "memset(bg)",
                )?;
            }
            check(
                sys::cuMemcpyHtoDAsync_v2(
                    self.page_ptrs_dev,
                    page_ptrs_host.as_ptr().cast(),
                    page_ptrs_host.len() * 8,
                    self.stream,
                ),
                "htod(page_ptrs)",
            )?;
            check(sys::cuStreamSynchronize(self.stream), "sync(setup)")?;

            // Measure PTX coalesced read bandwidth across all active mapped pages.
            let grid_blocks = total_pages.max(64) as u32;
            let mut ptrs_arg = self.page_ptrs_dev;
            let mut npg_arg = total_pages as u32;
            let mut vcount_arg = (page / 16) as u32;
            let mut sink_arg = self.read_sink;
            let mut kparams: [*mut std::ffi::c_void; 4] = [
                (&mut ptrs_arg as *mut u64).cast(),
                (&mut npg_arg as *mut u32).cast(),
                (&mut vcount_arg as *mut u32).cast(),
                (&mut sink_arg as *mut u64).cast(),
            ];
            check(
                sys::cuLaunchKernel(
                    self.fn_stream_read,
                    grid_blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    kparams.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "stream_read warmup",
            )?;
            check(sys::cuStreamSynchronize(self.stream), "sync(read warmup)")?;

            let mut read_bw = Vec::with_capacity(5);
            for _ in 0..5 {
                check(sys::cuEventRecord(self.ev_start, self.stream), "ev_start")?;
                check(
                    sys::cuLaunchKernel(
                        self.fn_stream_read,
                        grid_blocks,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        self.stream,
                        kparams.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    "stream_read",
                )?;
                check(sys::cuEventRecord(self.ev_end, self.stream), "ev_end")?;
                check(sys::cuEventSynchronize(self.ev_end), "ev_sync")?;
                let mut ms = 0.0f32;
                check(
                    sys::cuEventElapsedTime(&mut ms, self.ev_start, self.ev_end),
                    "elapsed",
                )?;
                read_bw.push((grid_blocks as f64 * page as f64) / (ms as f64 * 1e6));
            }
            let kernel_read_gbps = summarize(&mut read_bw).median;

            // Measure DtoD copy bandwidth into the 64 MiB ring sink.
            let dtod_copies = total_pages.clamp(32, 128);
            for i in 0..8 {
                let src = page_ptrs_host[i % total_pages];
                let dst = self.dtod_sink + ((i % 32) * page) as u64;
                check(
                    sys::cuMemcpyDtoDAsync_v2(dst, src, page, self.stream),
                    "dtod warmup",
                )?;
            }
            check(sys::cuStreamSynchronize(self.stream), "sync(dtod warmup)")?;

            let mut dtod_bw = Vec::with_capacity(5);
            for _ in 0..5 {
                check(sys::cuEventRecord(self.ev_start, self.stream), "dtod start")?;
                for i in 0..dtod_copies {
                    let src = page_ptrs_host[i % total_pages];
                    let dst = self.dtod_sink + ((i % 32) * page) as u64;
                    check(
                        sys::cuMemcpyDtoDAsync_v2(dst, src, page, self.stream),
                        "dtod",
                    )?;
                }
                check(sys::cuEventRecord(self.ev_end, self.stream), "dtod end")?;
                check(sys::cuEventSynchronize(self.ev_end), "dtod sync")?;
                let mut ms = 0.0f32;
                check(
                    sys::cuEventElapsedTime(&mut ms, self.ev_start, self.ev_end),
                    "dtod elapsed",
                )?;
                dtod_bw.push((2.0 * dtod_copies as f64 * page as f64) / (ms as f64 * 1e6));
            }
            let dtod_rw_gbps = summarize(&mut dtod_bw).median;

            // Time VMM control-plane operations on the probe slot while background pages stay mapped.
            let probe_va = reservations[0].0 + (pages_per_tenant * page) as u64;
            let mut s_create = Vec::with_capacity(iters);
            let mut s_map = Vec::with_capacity(iters);
            let mut s_access = Vec::with_capacity(iters);
            let mut s_scrub = Vec::with_capacity(iters);
            let mut s_unmap = Vec::with_capacity(iters);
            let mut s_release = Vec::with_capacity(iters);
            let mut s_prepare = Vec::with_capacity(iters);

            let mut probe_arg = probe_va;
            let mut touch_params: [*mut std::ffi::c_void; 4] = [
                (&mut probe_arg as *mut u64).cast(),
                (&mut ptrs_arg as *mut u64).cast(),
                (&mut npg_arg as *mut u32).cast(),
                (&mut sink_arg as *mut u64).cast(),
            ];

            for iter in 0..(warmup + iters) {
                let mut h = 0;
                let t0 = Instant::now();
                check(sys::cuMemCreate(&mut h, page, &prop, 0), "create(probe)")?;
                let d_create = t0.elapsed().as_secs_f64() * 1e6;

                let t1 = Instant::now();
                check(sys::cuMemMap(probe_va, page, 0, h, 0), "map(probe)")?;
                let d_map = t1.elapsed().as_secs_f64() * 1e6;

                let t2 = Instant::now();
                check(
                    sys::cuMemSetAccess(probe_va, page, &access, 1),
                    "access(probe)",
                )?;
                let d_access = t2.elapsed().as_secs_f64() * 1e6;

                let t3 = Instant::now();
                check(
                    sys::cuMemsetD8Async(probe_va, 0, page, self.stream),
                    "scrub(probe)",
                )?;
                check(sys::cuStreamSynchronize(self.stream), "sync(scrub)")?;
                let d_scrub = t3.elapsed().as_secs_f64() * 1e6;

                if hot_tlb {
                    check(
                        sys::cuLaunchKernel(
                            self.fn_touch,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            self.stream,
                            touch_params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ),
                        "touch",
                    )?;
                    check(sys::cuStreamSynchronize(self.stream), "sync(touch)")?;
                }

                let t4 = Instant::now();
                check(sys::cuMemUnmap(probe_va, page), "unmap(probe)")?;
                let d_unmap = t4.elapsed().as_secs_f64() * 1e6;

                let t5 = Instant::now();
                check(sys::cuMemRelease(h), "release(probe)")?;
                let d_release = t5.elapsed().as_secs_f64() * 1e6;

                if iter >= warmup {
                    s_create.push(d_create);
                    s_map.push(d_map);
                    s_access.push(d_access);
                    s_scrub.push(d_scrub);
                    s_unmap.push(d_unmap);
                    s_release.push(d_release);
                    s_prepare.push(d_map + d_access + d_scrub);
                }
            }

            let (mut free_b, mut total_b) = (0usize, 0usize);
            check(
                sys::cuMemGetInfo_v2(&mut free_b, &mut total_b),
                "cuMemGetInfo",
            )?;
            let used_mib = (total_b - free_b) as f64 / (1024.0 * 1024.0);

            for (va, h) in bg_mappings {
                check(sys::cuMemUnmap(va, page), "cleanup unmap")?;
                check(sys::cuMemRelease(h), "cleanup release")?;
            }
            for (va, bytes) in reservations {
                check(sys::cuMemAddressFree(va, bytes), "cleanup free")?;
            }

            let c = summarize(&mut s_create);
            let m = summarize(&mut s_map);
            let a = summarize(&mut s_access);
            let sc = summarize(&mut s_scrub);
            let u = summarize(&mut s_unmap);
            let r = summarize(&mut s_release);
            let p = summarize(&mut s_prepare);
            let active_mib = (total_pages * page) as f64 / (1024.0 * 1024.0);

            println!(
                "{sweep_name},{tenants},{pages_per_tenant},{total_pages},{active_mib:.1},{used_mib:.1},{iters},{hot_tlb},\
                 {:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
                c.median,
                c.p99,
                m.median,
                m.p99,
                a.median,
                a.p99,
                sc.median,
                sc.p99,
                u.median,
                u.p99,
                r.median,
                r.p99,
                p.median,
                p.p99,
                kernel_read_gbps,
                dtod_rw_gbps
            );
            eprintln!(
                "[{sweep_name:11}] T={tenants:2} N/t={pages_per_tenant:3} total={total_pages:4} ({active_mib:6.0} MiB) | \
                 acc={:.1} scrub={:.1} unmap={:.1}(p99={:.1}) us | rd={:.1} GB/s",
                a.median, sc.median, u.median, u.p99, kernel_read_gbps
            );
        }
        Ok(())
    }
}

impl Drop for BenchEnv {
    fn drop(&mut self) {
        // SAFETY: Releases all CUDA handles allocated in `BenchEnv::new`.
        unsafe {
            let _ = sys::cuMemFree_v2(self.page_ptrs_dev);
            let _ = sys::cuMemFree_v2(self.read_sink);
            let _ = sys::cuMemFree_v2(self.dtod_sink);
            let _ = sys::cuModuleUnload(self.module);
            let _ = sys::cuEventDestroy_v2(self.ev_start);
            let _ = sys::cuEventDestroy_v2(self.ev_end);
            let _ = sys::cuStreamDestroy_v2(self.stream);
            let _ = sys::cuCtxDestroy_v2(self.ctx);
        }
    }
}

fn main() -> Result<(), String> {
    let env = BenchEnv::new(2048)?;
    assert_eq!(env.page_bytes, 2 * 1024 * 1024);

    // Warm up GPU boost clocks before recording timed points.
    // SAFETY: `dtod_sink` has 32 pages allocated and `stream` is valid.
    unsafe {
        for _ in 0..100 {
            check(
                sys::cuMemsetD8Async(env.dtod_sink, 0x5A, 32 * env.page_bytes, env.stream),
                "clock warmup",
            )?;
        }
        check(sys::cuStreamSynchronize(env.stream), "clock warmup sync")?;
    }

    println!(
        "sweep,tenants,pages_per_tenant,total_active_pages,active_mib,gpu_used_mib,iters,hot_tlb,\
         create_p50_us,create_p99_us,map_p50_us,map_p99_us,access_p50_us,access_p99_us,\
         scrub_p50_us,scrub_p99_us,unmap_p50_us,unmap_p99_us,release_p50_us,release_p99_us,\
         prepare_p50_us,prepare_p99_us,kernel_read_gbps,dtod_rw_gbps"
    );

    let (warmup, iters) = (30, 200);

    for &t in &[1usize, 2, 4, 8, 16] {
        for &n in &[1usize, 4, 16, 64, 128] {
            env.run_point("grid", t, n, warmup, iters, true)?;
        }
    }
    for &total in &[16usize, 64, 128] {
        for &t in &[1usize, 2, 4, 8, 16] {
            env.run_point("fixed_total", t, total / t, warmup, iters, true)?;
        }
    }
    for &(t, n) in &[(1usize, 1usize), (1, 16), (1, 128), (16, 128)] {
        env.run_point("cold_tlb", t, n, warmup, iters, false)?;
    }

    Ok(())
}
