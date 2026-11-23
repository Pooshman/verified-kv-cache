//! Trusted CUDA Virtual Memory Management (VMM) wrapper.
//!
//! This is the only module in the crate allowed to use `unsafe` or call
//! `cudarc::driver::sys`. Everything outside `vmm` is `#![forbid(unsafe_code)]`.
//!
//! Guarantees enforced by Rust's type system here:
//! - [`VaReservation`] and [`PhysicalPage`] are non-`Copy` and auto-free on [`Drop`].
//! - [`VmmContext::map_page`] consumes a [`PhysicalPage`] and returns a [`MappedPage`],
//!   preventing the same physical page from being double-mapped.

use cudarc::driver::sys;

/// Active CUDA device handle and its VMM allocation granularity (2 MiB on RTX 4060).
pub struct VmmContext {
    device: sys::CUdevice,
    _ctx: sys::CUcontext,
    page_bytes: usize,
}

/// Contiguous virtual address range reserved for one request (0 bytes of VRAM until mapped).
pub struct VaReservation {
    base: sys::CUdeviceptr,
    reserved_bytes: usize,
}

/// One owned physical page in GPU VRAM (non-`Copy`, so it can't be double-mapped).
pub struct PhysicalPage {
    handle: sys::CUmemGenericAllocationHandle,
    page_bytes: usize,
}

/// A physical page currently wired to a page-aligned offset inside a [`VaReservation`].
pub struct MappedPage {
    handle: sys::CUmemGenericAllocationHandle,
    offset: usize,
    page_bytes: usize,
}

impl Drop for VaReservation {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.reserved_bytes` came from `cuMemAddressReserve`
        // and `VaReservation` is non-`Copy`, so this range is freed exactly once.
        unsafe {
            let _ = sys::cuMemAddressFree(self.base, self.reserved_bytes);
        }
    }
}

impl Drop for PhysicalPage {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from `cuMemCreate` and ownership was not moved into
        // a `MappedPage`, so this physical handle is released exactly once.
        unsafe {
            let _ = sys::cuMemRelease(self.handle);
        }
    }
}

impl VmmContext {
    /// Initializes CUDA on `device_ordinal`, verifies VMM support, and queries `page_bytes`.
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        // SAFETY: All output pointers are valid stack locals and `device` is validated
        // by `cuDeviceGet` before being passed to subsequent driver calls.
        unsafe {
            check(sys::cuInit(0))?;

            let mut device = 0;
            check(sys::cuDeviceGet(&mut device, device_ordinal))?;

            let mut vmm = 0;
            check(sys::cuDeviceGetAttribute(
                &mut vmm,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                device,
            ))?;
            if vmm != 1 {
                return Err("Device does not support CUDA VMM".into());
            }

            let mut ctx = std::ptr::null_mut();
            check(sys::cuDevicePrimaryCtxRetain(&mut ctx, device))?;
            check(sys::cuCtxSetCurrent(ctx))?;

            let prop = alloc_prop(device);
            let mut page_bytes = 0;
            check(sys::cuMemGetAllocationGranularity(
                &mut page_bytes,
                &prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ))?;

            Ok(Self {
                device,
                _ctx: ctx,
                page_bytes,
            })
        }
    }

    /// Returns the GPU's minimum VMM page size in bytes (2 MiB on RTX 4060).
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Reserves a contiguous virtual address range (0 physical VRAM used yet).
    pub fn reserve_va(&self, reserved_bytes: usize) -> Result<VaReservation, String> {
        if reserved_bytes == 0 || !reserved_bytes.is_multiple_of(self.page_bytes) {
            return Err(format!(
                "reserved_bytes ({reserved_bytes}) must be a non-zero multiple of {}",
                self.page_bytes
            ));
        }
        let mut base: sys::CUdeviceptr = 0;
        // SAFETY: `reserved_bytes` is a non-zero multiple of `self.page_bytes` and `&mut base`
        // is a valid stack pointer.
        unsafe {
            check(sys::cuMemAddressReserve(&mut base, reserved_bytes, 0, 0, 0))?;
        }
        Ok(VaReservation {
            base,
            reserved_bytes,
        })
    }

    /// Allocates one `page_bytes` physical page in GPU VRAM.
    pub fn alloc_page(&self) -> Result<PhysicalPage, String> {
        let prop = alloc_prop(self.device);
        let mut handle = 0;
        // SAFETY: `self.page_bytes` is the driver-reported minimum granularity and `&mut handle`
        // is a valid stack pointer.
        unsafe {
            check(sys::cuMemCreate(&mut handle, self.page_bytes, &prop, 0))?;
        }
        Ok(PhysicalPage {
            handle,
            page_bytes: self.page_bytes,
        })
    }

    /// Wires `page` to `va.base + offset` and grants GPU read/write access.
    pub fn map_page(
        &self,
        va: &mut VaReservation,
        offset: usize,
        page: PhysicalPage,
    ) -> Result<MappedPage, String> {
        if !offset.is_multiple_of(self.page_bytes)
            || offset
                .checked_add(self.page_bytes)
                .is_none_or(|end| end > va.reserved_bytes)
        {
            return Err("offset out of bounds or not page-aligned".into());
        }
        let handle = page.handle;
        let page_bytes = page.page_bytes;

        // SAFETY: `offset` is page-aligned and `[offset, offset + page_bytes)` lies inside
        // `va`'s reserved range. If `cuMemSetAccess` fails, we unmap before returning so `page`
        // drops cleanly without leaving a dangling mapping.
        unsafe {
            let ptr = va.base + offset as u64;
            check(sys::cuMemMap(ptr, page_bytes, 0, handle, 0))?;

            let mut access: sys::CUmemAccessDesc = std::mem::zeroed();
            access.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = self.device;
            access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if let Err(err) = check(sys::cuMemSetAccess(ptr, page_bytes, &access, 1)) {
                let _ = sys::cuMemUnmap(ptr, page_bytes);
                return Err(err);
            }
        }

        // Ownership of `handle` moved into `MappedPage`; prevent `PhysicalPage::drop`
        // from calling `cuMemRelease` while the page is still mapped.
        std::mem::forget(page);
        Ok(MappedPage {
            handle,
            offset,
            page_bytes,
        })
    }

    /// Unwires `mapped` from `va` and returns ownership of its [`PhysicalPage`].
    pub fn unmap_page(
        &self,
        va: &mut VaReservation,
        mapped: MappedPage,
    ) -> Result<PhysicalPage, String> {
        // SAFETY: `mapped` represents a live mapping of `mapped.page_bytes` at
        // `va.base + mapped.offset`.
        unsafe {
            let ptr = va.base + mapped.offset as u64;
            check(sys::cuMemUnmap(ptr, mapped.page_bytes))?;
        }
        Ok(PhysicalPage {
            handle: mapped.handle,
            page_bytes: mapped.page_bytes,
        })
    }
}

// --- Private CUDA FFI helpers ---

fn check(result: sys::CUresult) -> Result<(), String> {
    if result == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA operation failed: {result:?}"))
    }
}

fn alloc_prop(device: sys::CUdevice) -> sys::CUmemAllocationProp {
    // SAFETY: `CUmemAllocationProp` is a plain C POD struct where all-zeroes is valid.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn driver_supports_vmm() -> Result<(), String> {
        // SAFETY: All output pointers are valid stack locals; `name` is NUL-terminated by CUDA.
        unsafe {
            check(sys::cuInit(0))?;
            let mut device = 0;
            check(sys::cuDeviceGet(&mut device, 0))?;
            let mut name = [0_i8; 256];
            check(sys::cuDeviceGetName(
                name.as_mut_ptr(),
                name.len() as i32,
                device,
            ))?;
            let mut version = 0;
            check(sys::cuDriverGetVersion(&mut version))?;
            let mut vmm = 0;
            check(sys::cuDeviceGetAttribute(
                &mut vmm,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                device,
            ))?;
            let prop = alloc_prop(device);
            let mut granularity = 0;
            check(sys::cuMemGetAllocationGranularity(
                &mut granularity,
                &prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ))?;
            println!("device={}", CStr::from_ptr(name.as_ptr()).to_string_lossy());
            println!("driver_api={version}");
            println!("vmm_supported={vmm}");
            println!("minimum_page_bytes={granularity}");
            if vmm != 1 || granularity == 0 {
                return Err("The device does not provide the required VMM capability".into());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn reserve_va_and_drop() -> Result<(), String> {
        let vmm = VmmContext::new(0)?;
        let size = 2 * vmm.page_bytes();
        let res = vmm.reserve_va(size)?;
        println!("reserved {} bytes at 0x{:x}", res.reserved_bytes, res.base);
        assert_ne!(res.base, 0);
        assert_eq!(res.base as usize % vmm.page_bytes(), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn alloc_and_map_one_page() -> Result<(), String> {
        let vmm = VmmContext::new(0)?;
        let mut va = vmm.reserve_va(2 * vmm.page_bytes())?;
        let page = vmm.alloc_page()?;
        let mapped = vmm.map_page(&mut va, 0, page)?;
        println!(
            "mapped 1 page ({} bytes) at 0x{:x}",
            mapped.page_bytes, va.base
        );
        let _page_back = vmm.unmap_page(&mut va, mapped)?;
        Ok(())
    }
}
