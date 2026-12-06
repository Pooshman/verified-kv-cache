//! Reproduces three CUDA VMM hazards on a GPU and verifies how `CacheManager<VmmContext>` handles them:
//! 1. Unscrubbed physical page reuse leaks prior tenant bytes across `cuMemUnmap -> cuMemMap`.
//! 2. Mapping without `cuMemSetAccess` fails on host memory ops and faults on GPU stores.
//! 3. Unmapping while a kernel is in flight faults; `CacheManager` syncs and quarantines failed teardown.
//!
//! Run on an NVIDIA GPU host:
//!   cargo run --release --features cuda --example vmm_hazards

use cudarc::driver::sys;
use std::cell::Cell;
use std::ffi::CString;
use std::process::Command;
use std::rc::Rc;
use std::time::Instant;
use verified_kv_cache::vmm::VmmContext;
use verified_kv_cache::{BackendError, CacheError, CacheManager, PageBackend};

const PTX_KERNELS: &str = r#".version 7.0
.target sm_75
.address_size 64

.visible .entry store_u32(
    .param .u64 ptr,
    .param .u32 val
)
{
    .reg .u64 %rd1;
    .reg .u32 %r1;
    ld.param.u64 %rd1, [ptr];
    ld.param.u32 %r1, [val];
    st.global.u32 [%rd1], %r1;
    ret;
}

.visible .entry delay_then_store_u32(
    .param .u64 ptr,
    .param .u32 val,
    .param .u64 cycles
)
{
    .reg .u64 %rd_ptr, %rd_cycles, %rd_start, %rd_now, %rd_diff;
    .reg .u32 %r_val;
    .reg .pred %p1;
    ld.param.u64 %rd_ptr, [ptr];
    ld.param.u32 %r_val, [val];
    ld.param.u64 %rd_cycles, [cycles];
    mov.u64 %rd_start, %clock64;
LOOP:
    mov.u64 %rd_now, %clock64;
    sub.u64 %rd_diff, %rd_now, %rd_start;
    setp.lt.u64 %p1, %rd_diff, %rd_cycles;
    @%p1 bra LOOP;
    st.global.u32 [%rd_ptr], %r_val;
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

struct RawCudaEnv {
    device: sys::CUdevice,
    ctx: sys::CUcontext,
    page_bytes: usize,
}

impl RawCudaEnv {
    fn init() -> Result<Self, String> {
        // SAFETY: All out-pointers are valid stack locals; context is destroyed on Drop.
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
            Ok(Self {
                device,
                ctx,
                page_bytes,
            })
        }
    }
}

impl Drop for RawCudaEnv {
    fn drop(&mut self) {
        // SAFETY: `self.ctx` was created by `cuCtxCreate_v2` in `init()`.
        unsafe {
            let _ = sys::cuCtxDestroy_v2(self.ctx);
        }
    }
}

fn build_sentinel_page(page_bytes: usize) -> Vec<u8> {
    let banner = b"TENANT_A_SECRET_KV_TOKEN_PAYLOAD_0xDEADBEEF";
    let mut buf = vec![0u8; page_bytes];
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = [0xDE, 0xAD, 0xBE, 0xEF][i % 4];
    }
    buf[..banner.len()].copy_from_slice(banner);
    buf
}

fn spawn_self(arg: &str) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let out = Command::new(exe)
        .arg(arg)
        .output()
        .map_err(|e| format!("spawn {arg}: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "child {arg} failed ({}): stdout={stdout} stderr={stderr}",
            out.status
        ));
    }
    Ok(stdout)
}

fn run_hazard1_unscrubbed_reuse() -> Result<(), String> {
    println!("=== Hazard 1: Unscrubbed physical page reuse ===");

    // Raw VMM: unmap from tenant A and remap the same handle to tenant B without clearing.
    {
        let env = RawCudaEnv::init()?;
        let page = env.page_bytes;
        let prop = alloc_prop(env.device);
        let access = rw_access(env.device);
        let sentinel = build_sentinel_page(page);

        // SAFETY: All VAs, handles, and host buffers are page-sized and owned locally.
        unsafe {
            let mut handle = 0;
            check(sys::cuMemCreate(&mut handle, page, &prop, 0), "cuMemCreate")?;

            let mut va_a = 0;
            check(
                sys::cuMemAddressReserve(&mut va_a, page, 0, 0, 0),
                "reserve(A)",
            )?;
            check(sys::cuMemMap(va_a, page, 0, handle, 0), "map(A)")?;
            check(sys::cuMemSetAccess(va_a, page, &access, 1), "set_access(A)")?;
            check(
                sys::cuMemcpyHtoD_v2(va_a, sentinel.as_ptr().cast(), page),
                "htod(A)",
            )?;
            check(sys::cuCtxSynchronize(), "sync(A)")?;

            // Reserve B before freeing A so the two reservations have distinct VAs.
            let mut va_b = 0;
            check(
                sys::cuMemAddressReserve(&mut va_b, page, 0, 0, 0),
                "reserve(B)",
            )?;
            assert_ne!(va_a, va_b);
            check(sys::cuMemUnmap(va_a, page), "unmap(A)")?;
            check(sys::cuMemAddressFree(va_a, page), "free(A)")?;

            check(sys::cuMemMap(va_b, page, 0, handle, 0), "map(B)")?;
            check(sys::cuMemSetAccess(va_b, page, &access, 1), "set_access(B)")?;

            let mut leaked = vec![0u8; page];
            check(
                sys::cuMemcpyDtoH_v2(leaked.as_mut_ptr().cast(), va_b, page),
                "dtoh(B)",
            )?;
            check(sys::cuCtxSynchronize(), "sync(B)")?;

            let matched = leaked.iter().zip(&sentinel).filter(|(a, b)| a == b).count();
            println!(
                "  raw VMM:      leaked {matched}/{page} bytes ({:.2}%), prefix={:?}",
                matched as f64 * 100.0 / page as f64,
                String::from_utf8_lossy(&leaked[..43]),
            );
            assert_eq!(matched, page);

            check(sys::cuMemUnmap(va_b, page), "unmap(B)")?;
            check(sys::cuMemAddressFree(va_b, page), "free(B)")?;
            check(sys::cuMemRelease(handle), "release")?;
        }
    }

    // CacheManager: same physical page recycled through the free pool must be zeroed.
    {
        let mut cache = CacheManager::new(VmmContext::new(0)?);
        let page = cache.page_bytes();
        let sentinel = build_sentinel_page(page);

        let req_a = cache.create_request(page).map_err(|e| format!("{e:?}"))?;
        cache.prepare(req_a, page).map_err(|e| format!("{e:?}"))?;
        cache
            .write(req_a, &sentinel)
            .map_err(|e| format!("{e:?}"))?;
        let va_a = cache.view(req_a).map_err(|e| format!("{e:?}"))?.address();

        let req_b = cache.create_request(page).map_err(|e| format!("{e:?}"))?;
        assert_ne!(
            va_a,
            cache.view(req_b).map_err(|e| format!("{e:?}"))?.address()
        );

        cache.release_request(req_a).map_err(|e| format!("{e:?}"))?;
        assert_eq!(cache.stats().free_pages, 1);

        cache.prepare(req_b, page).map_err(|e| format!("{e:?}"))?;
        assert_eq!(cache.stats().free_pages, 0);
        assert_eq!(cache.stats().mapped_pages, 1);

        let view_b = cache.view(req_b).map_err(|e| format!("{e:?}"))?;
        let mut readback = vec![0xFFu8; page];
        // SAFETY: `view_b` holds a mapped, accessible page-sized reservation while alive.
        unsafe {
            check(
                sys::cuMemcpyDtoH_v2(readback.as_mut_ptr().cast(), view_b.address(), page),
                "dtoh(CacheManager)",
            )?;
            check(sys::cuCtxSynchronize(), "sync(CacheManager)")?;
        }
        let non_zero = readback.iter().filter(|&&b| b != 0).count();
        println!("  CacheManager: non-zero {non_zero}/{page} bytes (free_pages 1 -> 0)");
        assert_eq!(non_zero, 0);
        cache.shutdown().map_err(|e| format!("{e:?}"))?;
    }

    Ok(())
}

fn run_hazard2_probe(mode: &str) -> Result<(), String> {
    let env = RawCudaEnv::init()?;
    let page = env.page_bytes;
    let prop = alloc_prop(env.device);
    let access = rw_access(env.device);

    // SAFETY: Each probe runs in its own subprocess so sticky CUDA faults stay isolated.
    unsafe {
        let mut handle = 0;
        check(sys::cuMemCreate(&mut handle, page, &prop, 0), "cuMemCreate")?;
        let mut va = 0;
        check(sys::cuMemAddressReserve(&mut va, page, 0, 0, 0), "reserve")?;
        check(sys::cuMemMap(va, page, 0, handle, 0), "map")?;

        if mode == "kernel-with-access" {
            check(sys::cuMemSetAccess(va, page, &access, 1), "set_access")?;
        }

        let mut host_buf = vec![0xAAu8; 4096];
        match mode {
            "memset" => {
                let r1 = sys::cuMemsetD8_v2(va, 0xAA, 4096);
                let r2 = sys::cuCtxSynchronize();
                println!(
                    "  cuMemsetD8_v2    (no access): immediate={r1:?} ({}) sync={r2:?}",
                    r1 as u32
                );
            }
            "htod" => {
                let r1 = sys::cuMemcpyHtoD_v2(va, host_buf.as_ptr().cast(), host_buf.len());
                let r2 = sys::cuCtxSynchronize();
                println!(
                    "  cuMemcpyHtoD_v2  (no access): immediate={r1:?} ({}) sync={r2:?}",
                    r1 as u32
                );
            }
            "dtoh" => {
                let r1 = sys::cuMemcpyDtoH_v2(host_buf.as_mut_ptr().cast(), va, host_buf.len());
                let r2 = sys::cuCtxSynchronize();
                println!(
                    "  cuMemcpyDtoH_v2  (no access): immediate={r1:?} ({}) sync={r2:?}",
                    r1 as u32
                );
            }
            "dtod" => {
                let mut src = 0;
                check(sys::cuMemAlloc_v2(&mut src, 4096), "cuMemAlloc")?;
                let r1 = sys::cuMemcpyDtoD_v2(va, src, 4096);
                let r2 = sys::cuCtxSynchronize();
                println!(
                    "  cuMemcpyDtoD_v2  (no access): immediate={r1:?} ({}) sync={r2:?}",
                    r1 as u32
                );
                let _ = sys::cuMemFree_v2(src);
            }
            "kernel-no-access" | "kernel-with-access" => {
                let ptx = CString::new(PTX_KERNELS).unwrap();
                let mut module = std::ptr::null_mut();
                check(
                    sys::cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
                    "load ptx",
                )?;
                let name = CString::new("store_u32").unwrap();
                let mut func = std::ptr::null_mut();
                check(
                    sys::cuModuleGetFunction(&mut func, module, name.as_ptr()),
                    "get fn",
                )?;

                let mut ptr_arg = va;
                let mut val_arg: u32 = 0x1234_5678;
                let mut params: [*mut std::ffi::c_void; 2] = [
                    (&mut ptr_arg as *mut u64).cast(),
                    (&mut val_arg as *mut u32).cast(),
                ];
                let r_launch = sys::cuLaunchKernel(
                    func,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                let r_sync = sys::cuCtxSynchronize();
                if mode == "kernel-no-access" {
                    println!(
                        "  PTX store_u32    (no access): launch={r_launch:?} sync={r_sync:?} ({})",
                        r_sync as u32
                    );
                } else {
                    let mut read_val: u32 = 0;
                    check(
                        sys::cuMemcpyDtoH_v2((&mut read_val as *mut u32).cast(), va, 4),
                        "dtoh",
                    )?;
                    println!(
                        "  PTX store_u32  (with access): launch={r_launch:?} sync={r_sync:?} readback=0x{read_val:08x}"
                    );
                    assert_eq!(read_val, 0x1234_5678);
                }
                let _ = sys::cuModuleUnload(module);
            }
            _ => return Err(format!("unknown probe: {mode}")),
        }

        let _ = sys::cuMemUnmap(va, page);
        let _ = sys::cuMemAddressFree(va, page);
        let _ = sys::cuMemRelease(handle);
    }
    Ok(())
}

fn run_hazard2_missing_access() -> Result<(), String> {
    println!("\n=== Hazard 2: Mapping without cuMemSetAccess ===");
    for probe in [
        "hazard2:memset",
        "hazard2:htod",
        "hazard2:dtoh",
        "hazard2:dtod",
        "hazard2:kernel-no-access",
        "hazard2:kernel-with-access",
    ] {
        print!("{}", spawn_self(probe)?);
    }
    Ok(())
}

fn run_hazard3_race_probe() -> Result<(), String> {
    let env = RawCudaEnv::init()?;
    let page = env.page_bytes;
    let prop = alloc_prop(env.device);
    let access = rw_access(env.device);

    // SAFETY: Runs in an isolated subprocess to observe the fault from unmapping an in-flight VA.
    unsafe {
        let mut handle = 0;
        check(sys::cuMemCreate(&mut handle, page, &prop, 0), "cuMemCreate")?;
        let mut va = 0;
        check(sys::cuMemAddressReserve(&mut va, page, 0, 0, 0), "reserve")?;
        check(sys::cuMemMap(va, page, 0, handle, 0), "map")?;
        check(sys::cuMemSetAccess(va, page, &access, 1), "set_access")?;

        let mut stream = std::ptr::null_mut();
        check(
            sys::cuStreamCreate(
                &mut stream,
                sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
            ),
            "cuStreamCreate",
        )?;

        let ptx = CString::new(PTX_KERNELS).unwrap();
        let mut module = std::ptr::null_mut();
        check(
            sys::cuModuleLoadData(&mut module, ptx.as_ptr().cast()),
            "load ptx",
        )?;
        let name = CString::new("delay_then_store_u32").unwrap();
        let mut func = std::ptr::null_mut();
        check(
            sys::cuModuleGetFunction(&mut func, module, name.as_ptr()),
            "get fn",
        )?;

        let mut ptr_arg = va;
        let mut val_arg: u32 = 0xCAFE_BABE;
        let mut cycles_arg: u64 = 150_000_000;
        let mut params: [*mut std::ffi::c_void; 3] = [
            (&mut ptr_arg as *mut u64).cast(),
            (&mut val_arg as *mut u32).cast(),
            (&mut cycles_arg as *mut u64).cast(),
        ];
        check(
            sys::cuLaunchKernel(
                func,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
            "launch delay kernel",
        )?;

        let q_before = sys::cuStreamQuery(stream);
        let t0 = Instant::now();
        let unmap_res = sys::cuMemUnmap(va, page);
        let unmap_us = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = Instant::now();
        let sync_res = sys::cuStreamSynchronize(stream);
        let sync_ms = t1.elapsed().as_secs_f64() * 1e3;

        println!(
            "  unmap during kernel: query={q_before:?} unmap={unmap_res:?} ({unmap_us:.1} us) sync={sync_res:?} ({sync_ms:.2} ms)"
        );

        let _ = sys::cuModuleUnload(module);
        let _ = sys::cuStreamDestroy_v2(stream);
        let _ = sys::cuMemAddressFree(va, page);
        let _ = sys::cuMemRelease(handle);
    }
    Ok(())
}

struct FaultInjectingVmm {
    inner: VmmContext,
    fail_next_wait: Rc<Cell<bool>>,
    fail_next_release: Rc<Cell<bool>>,
}

impl PageBackend for FaultInjectingVmm {
    type Reservation = <VmmContext as PageBackend>::Reservation;
    type Page = <VmmContext as PageBackend>::Page;
    type Mapping = <VmmContext as PageBackend>::Mapping;
    type Address = <VmmContext as PageBackend>::Address;

    fn page_bytes(&self) -> usize {
        self.inner.page_bytes()
    }
    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError> {
        self.inner.reserve(bytes)
    }
    fn address(&self, r: &Self::Reservation) -> Self::Address {
        self.inner.address(r)
    }
    fn create_page(&mut self) -> Result<Self::Page, BackendError> {
        self.inner.create_page()
    }
    fn map(
        &mut self,
        r: &Self::Reservation,
        o: usize,
        p: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)> {
        self.inner.map(r, o, p)
    }
    fn unmap(&mut self, m: Self::Mapping) -> Result<Self::Page, (Self::Mapping, BackendError)> {
        self.inner.unmap(m)
    }
    fn set_access(&mut self, m: &Self::Mapping) -> Result<(), BackendError> {
        self.inner.set_access(m)
    }
    fn clear(&mut self, m: &Self::Mapping) -> Result<(), BackendError> {
        self.inner.clear(m)
    }
    fn write_bytes(
        &mut self,
        r: &Self::Reservation,
        o: usize,
        d: &[u8],
    ) -> Result<(), BackendError> {
        self.inner.write_bytes(r, o, d)
    }
    fn read_bytes(
        &mut self,
        r: &Self::Reservation,
        o: usize,
        l: usize,
    ) -> Result<Vec<u8>, BackendError> {
        self.inner.read_bytes(r, o, l)
    }
    fn free(&mut self, r: Self::Reservation) -> Result<(), (Self::Reservation, BackendError)> {
        self.inner.free(r)
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        if self.fail_next_wait.replace(false) {
            return Err(BackendError::SynchronizationFailed);
        }
        self.inner.wait()
    }

    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)> {
        if self.fail_next_release.replace(false) {
            return Err((page, BackendError::PageReleaseFailed));
        }
        self.inner.release(page)
    }
}

fn run_hazard3_async_and_quarantine() -> Result<(), String> {
    println!("\n=== Hazard 3: Async drain, unmap race, and quarantine ===");

    // Part A: async 32 MiB memset stays in flight until wait() drains it.
    {
        let env = RawCudaEnv::init()?;
        let page = env.page_bytes;
        let num_pages = 16usize;
        let total = num_pages * page;
        let prop = alloc_prop(env.device);
        let access = rw_access(env.device);

        // SAFETY: All 16 pages are mapped into `va` and released before exiting this block.
        unsafe {
            let mut va = 0;
            check(
                sys::cuMemAddressReserve(&mut va, total, 0, 0, 0),
                "reserve(32M)",
            )?;
            let mut handles = Vec::with_capacity(num_pages);
            for i in 0..num_pages {
                let mut h = 0;
                check(sys::cuMemCreate(&mut h, page, &prop, 0), "create")?;
                check(sys::cuMemMap(va + (i * page) as u64, page, 0, h, 0), "map")?;
                handles.push(h);
            }
            check(sys::cuMemSetAccess(va, total, &access, 1), "set_access")?;
            check(sys::cuMemsetD8_v2(va, 0xA5, total), "dirty")?;
            check(sys::cuCtxSynchronize(), "sync dirty")?;

            let mut stream = std::ptr::null_mut();
            check(
                sys::cuStreamCreate(
                    &mut stream,
                    sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                ),
                "cuStreamCreate",
            )?;

            let t_sub = Instant::now();
            for i in 0..num_pages {
                check(
                    sys::cuMemsetD8Async(va + (i * page) as u64, 0, page, stream),
                    "memset_async",
                )?;
            }
            let enqueue_us = t_sub.elapsed().as_secs_f64() * 1e6;
            let q_now = sys::cuStreamQuery(stream);

            let t_sync = Instant::now();
            check(sys::cuCtxSynchronize(), "wait")?;
            let wait_us = t_sync.elapsed().as_secs_f64() * 1e6;
            let q_done = sys::cuStreamQuery(stream);

            let mut host = vec![0xFFu8; total];
            check(
                sys::cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), va, total),
                "dtoh",
            )?;
            let non_zero = host.iter().filter(|&&b| b != 0).count();
            println!(
                "  32 MiB async scrub:  enqueue={enqueue_us:.1} us query={q_now:?} wait={wait_us:.1} us after={q_done:?} non_zero={non_zero}"
            );
            assert_eq!(q_done, sys::CUresult::CUDA_SUCCESS);
            assert_eq!(non_zero, 0);

            for (i, h) in handles.into_iter().enumerate() {
                check(sys::cuMemUnmap(va + (i * page) as u64, page), "unmap")?;
                check(sys::cuMemRelease(h), "release")?;
            }
            check(sys::cuMemAddressFree(va, total), "free")?;
            check(sys::cuStreamDestroy_v2(stream), "stream destroy")?;
        }
    }

    // Part B: unmap while a GPU kernel targets the VA (isolated subprocess).
    print!("{}", spawn_self("hazard3:race")?);

    // Part C: fault injection on live VmmContext verifies cleanup and quarantine.
    let fail_wait = Rc::new(Cell::new(false));
    let fail_release = Rc::new(Cell::new(false));
    let vmm = FaultInjectingVmm {
        inner: VmmContext::new(0)?,
        fail_next_wait: fail_wait.clone(),
        fail_next_release: fail_release.clone(),
    };
    let page = vmm.page_bytes();
    let mut cache = CacheManager::new(vmm);

    let req_a = cache.create_request(page).map_err(|e| format!("{e:?}"))?;
    cache.prepare(req_a, page).map_err(|e| format!("{e:?}"))?;
    cache
        .write(req_a, &vec![0xEEu8; page])
        .map_err(|e| format!("{e:?}"))?;
    cache.release_request(req_a).map_err(|e| format!("{e:?}"))?;
    assert_eq!(cache.stats().free_pages, 1);

    // Failed wait during prepare blocks views until retry_cleanup drains and unmaps.
    let req_b = cache.create_request(page).map_err(|e| format!("{e:?}"))?;
    fail_wait.set(true);
    assert_eq!(
        cache.prepare(req_b, page),
        Err(CacheError::Backend(BackendError::SynchronizationFailed))
    );
    assert_eq!(cache.stats().cleanup_pages, 1);
    assert_eq!(cache.view(req_b).err(), Some(CacheError::CleanupPending));

    cache.retry_cleanup(req_b).map_err(|e| format!("{e:?}"))?;
    assert_eq!(cache.stats().cleanup_pages, 0);
    assert_eq!(cache.stats().free_pages, 1);

    cache.prepare(req_b, page).map_err(|e| format!("{e:?}"))?;
    let va_b = cache.view(req_b).map_err(|e| format!("{e:?}"))?.address();
    let mut check_zero = vec![0xFFu8; page];
    // SAFETY: `va_b` is a prepared page in `cache`.
    unsafe {
        check(
            sys::cuMemcpyDtoH_v2(check_zero.as_mut_ptr().cast(), va_b, page),
            "dtoh",
        )?;
    }
    assert!(check_zero.iter().all(|&b| b == 0));

    // Failed wait during release refuses to unmap; retry succeeds.
    fail_wait.set(true);
    assert_eq!(
        cache.release_request(req_b),
        Err(CacheError::Backend(BackendError::SynchronizationFailed))
    );
    assert_eq!(cache.stats().mapped_pages, 1);
    assert_eq!(cache.view(req_b).err(), Some(CacheError::RequestReleasing));
    cache.release_request(req_b).map_err(|e| format!("{e:?}"))?;
    assert_eq!(cache.stats().free_pages, 1);

    // Failed release during shutdown quarantines the page until retry succeeds.
    fail_release.set(true);
    assert_eq!(
        cache.shutdown(),
        Err(CacheError::Backend(BackendError::PageReleaseFailed))
    );
    assert_eq!(cache.stats().quarantined_pages, 1);
    cache.shutdown().map_err(|e| format!("{e:?}"))?;
    assert_eq!(cache.stats().quarantined_pages, 0);

    println!(
        "  CacheManager recovery: prepare/release wait faults and shutdown quarantine passed (0 leaks)"
    );
    Ok(())
}

fn main() -> Result<(), String> {
    match std::env::args().nth(1).as_deref() {
        Some(s) if s.starts_with("hazard2:") => run_hazard2_probe(&s["hazard2:".len()..]),
        Some("hazard3:race") => run_hazard3_race_probe(),
        Some("hazard1") => run_hazard1_unscrubbed_reuse(),
        Some("hazard2") => run_hazard2_missing_access(),
        Some("hazard3") => run_hazard3_async_and_quarantine(),
        None | Some("all") => {
            run_hazard1_unscrubbed_reuse()?;
            run_hazard2_missing_access()?;
            run_hazard3_async_and_quarantine()?;
            Ok(())
        }
        Some(other) => Err(format!("unknown argument: {other}")),
    }
}
