//! Trusted CUDA Virtual Memory Management (VMM) wrapper.
//!
//! This is the only module in the crate allowed to use `unsafe` or call
//! `cudarc::driver::sys`. Everything outside `vmm` is `#![forbid(unsafe_code)]`.
//!
//! Guarantees enforced by Rust's type system here:
//! - [`VaReservation`] and [`PhysicalPage`] are non-`Copy` and auto-free on [`Drop`].
//! - [`VmmContext::map_page`] only accepts [`PhysicalPage<Clean>`] and consumes it into
//!   [`MappedPage`], preventing double-mapping and unscrubbed page reuse at compile time.
//! - [`VmmContext::unmap_page`] returns [`PhysicalPage<Dirty>`], forcing [`VmmContext::scrub_page`]
//!   before the physical page can be mapped into another request.

use crate::backend::{BackendError, PageBackend};
use cudarc::driver::sys;
use std::marker::PhantomData;

/// Active CUDA device handle, VMM page granularity (2 MiB on RTX 4060), and scratch VA for scrubbing.
pub struct VmmContext {
    device: sys::CUdevice,
    _ctx: sys::CUcontext,
    page_bytes: usize,
    scratch_va: sys::CUdeviceptr,
}

/// Contiguous virtual address range reserved for one request (0 bytes of VRAM until mapped).
pub struct VaReservation {
    base: sys::CUdeviceptr,
    reserved_bytes: usize,
}

/// Typestate marker: physical page may still hold another request's old bytes.
pub struct Dirty;

/// Typestate marker: physical page has been zeroed via `cuMemsetD8_v2` and synchronized.
pub struct Clean;

/// One owned physical page in GPU VRAM (non-`Copy`, parameterized by `Dirty` or `Clean`).
pub struct PhysicalPage<State> {
    handle: sys::CUmemGenericAllocationHandle,
    page_bytes: usize,
    _state: PhantomData<State>,
}

/// A physical page currently wired to a page-aligned offset inside a [`VaReservation`].
pub struct MappedPage {
    handle: sys::CUmemGenericAllocationHandle,
    offset: usize,
    page_bytes: usize,
}

/// Mapping handle used by [`PageBackend`] (`map` -> `set_access` -> `clear` -> `unmap`).
pub struct CudaMapping {
    ptr: sys::CUdeviceptr,
    handle: sys::CUmemGenericAllocationHandle,
    page_bytes: usize,
}

impl Drop for VmmContext {
    fn drop(&mut self) {
        // SAFETY: `self.scratch_va` was reserved for `self.page_bytes` in `VmmContext::new`.
        unsafe {
            let _ = sys::cuMemAddressFree(self.scratch_va, self.page_bytes);
        }
    }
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

impl<State> Drop for PhysicalPage<State> {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from `cuMemCreate` and ownership was not moved into
        // a `MappedPage`, so this physical handle is released exactly once.
        unsafe {
            let _ = sys::cuMemRelease(self.handle);
        }
    }
}

impl VmmContext {
    /// Initializes CUDA on `device_ordinal`, verifies VMM support, queries `page_bytes`,
    /// and reserves a 1-page `scratch_va` window for hardware zero-scrubbing.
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

            let mut scratch_va: sys::CUdeviceptr = 0;
            check(sys::cuMemAddressReserve(
                &mut scratch_va,
                page_bytes,
                0,
                0,
                0,
            ))?;

            Ok(Self {
                device,
                _ctx: ctx,
                page_bytes,
                scratch_va,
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

    /// Allocates one `page_bytes` physical page in GPU VRAM (starts [`Dirty`]).
    pub fn alloc_page(&self) -> Result<PhysicalPage<Dirty>, String> {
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
            _state: PhantomData,
        })
    }

    /// Zeroes all `page_bytes` of a [`Dirty`] physical page via `scratch_va` and returns [`Clean`].
    pub fn scrub_page(&self, page: PhysicalPage<Dirty>) -> Result<PhysicalPage<Clean>, String> {
        let handle = page.handle;
        let page_bytes = page.page_bytes;

        // SAFETY: `self.scratch_va` is a reserved 1-page VA window. We map `handle` there,
        // set read/write access, zero all bytes, synchronize, and unmap before returning.
        // If any step after `cuMemMap` fails, we unmap `scratch_va` so `page` drops cleanly.
        unsafe {
            check(sys::cuMemMap(self.scratch_va, page_bytes, 0, handle, 0))?;

            let access = rw_access(self.device);
            if let Err(err) = check(sys::cuMemSetAccess(self.scratch_va, page_bytes, &access, 1))
                .and_then(|()| check(sys::cuMemsetD8_v2(self.scratch_va, 0, page_bytes)))
                .and_then(|()| check(sys::cuCtxSynchronize()))
            {
                let _ = sys::cuMemUnmap(self.scratch_va, page_bytes);
                return Err(err);
            }

            check(sys::cuMemUnmap(self.scratch_va, page_bytes))?;
        }

        std::mem::forget(page);
        Ok(PhysicalPage {
            handle,
            page_bytes,
            _state: PhantomData,
        })
    }

    /// Wires a [`Clean`] page to `va.base + offset` and grants GPU read/write access.
    pub fn map_page(
        &self,
        va: &mut VaReservation,
        offset: usize,
        page: PhysicalPage<Clean>,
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

            let access = rw_access(self.device);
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

    /// Unwires `mapped` from `va` and returns it as [`PhysicalPage<Dirty>`].
    pub fn unmap_page(
        &self,
        va: &mut VaReservation,
        mapped: MappedPage,
    ) -> Result<PhysicalPage<Dirty>, String> {
        // SAFETY: `mapped` represents a live mapping of `mapped.page_bytes` at
        // `va.base + mapped.offset`.
        unsafe {
            let ptr = va.base + mapped.offset as u64;
            check(sys::cuMemUnmap(ptr, mapped.page_bytes))?;
        }
        Ok(PhysicalPage {
            handle: mapped.handle,
            page_bytes: mapped.page_bytes,
            _state: PhantomData,
        })
    }

    /// Copies host `data` into `va` at `offset` (caller must have mapped `[offset, offset + len)`).
    pub fn write_bytes(
        &self,
        va: &VaReservation,
        offset: usize,
        data: &[u8],
    ) -> Result<(), String> {
        if offset
            .checked_add(data.len())
            .is_none_or(|end| end > va.reserved_bytes)
        {
            return Err("write out of reservation bounds".into());
        }
        // SAFETY: `[offset, offset + data.len())` is within `va.reserved_bytes` and `data` is
        // a valid host slice for `data.len()` bytes.
        unsafe {
            check(sys::cuMemcpyHtoD_v2(
                va.base + offset as u64,
                data.as_ptr().cast(),
                data.len(),
            ))
        }
    }

    /// Copies `len` bytes from `va` at `offset` back to the host.
    pub fn read_bytes(
        &self,
        va: &VaReservation,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, String> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > va.reserved_bytes)
        {
            return Err("read out of reservation bounds".into());
        }
        let mut buf = vec![0_u8; len];
        // SAFETY: `[offset, offset + len)` is within `va.reserved_bytes` and `buf` has
        // `len` writable bytes.
        unsafe {
            check(sys::cuMemcpyDtoH_v2(
                buf.as_mut_ptr().cast(),
                va.base + offset as u64,
                len,
            ))?;
        }
        Ok(buf)
    }
}

impl PageBackend for VmmContext {
    type Reservation = VaReservation;
    type Page = PhysicalPage<Dirty>;
    type Mapping = CudaMapping;
    type Address = sys::CUdeviceptr;

    fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError> {
        self.reserve_va(bytes)
            .map_err(|_| BackendError::ReservationFailed)
    }

    fn create_page(&mut self) -> Result<Self::Page, BackendError> {
        self.alloc_page()
            .map_err(|_| BackendError::AllocationFailed)
    }

    fn map(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        page: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)> {
        if !offset.is_multiple_of(self.page_bytes)
            || offset
                .checked_add(self.page_bytes)
                .is_none_or(|end| end > reservation.reserved_bytes)
        {
            return Err((page, BackendError::MappingFailed));
        }
        let ptr = reservation.base + offset as u64;
        // SAFETY: `offset` is page-aligned and `[offset, offset + page_bytes)` lies inside
        // `reservation.reserved_bytes`. On failure `page` is returned intact to the caller.
        let res = unsafe { check(sys::cuMemMap(ptr, page.page_bytes, 0, page.handle, 0)) };
        if res.is_err() {
            return Err((page, BackendError::MappingFailed));
        }
        let handle = page.handle;
        let page_bytes = page.page_bytes;
        std::mem::forget(page);
        Ok(CudaMapping {
            ptr,
            handle,
            page_bytes,
        })
    }

    fn unmap(
        &mut self,
        mapping: Self::Mapping,
    ) -> Result<Self::Page, (Self::Mapping, BackendError)> {
        // SAFETY: `mapping` represents a live mapping of `mapping.page_bytes` at `mapping.ptr`.
        let res = unsafe { check(sys::cuMemUnmap(mapping.ptr, mapping.page_bytes)) };
        if res.is_err() {
            return Err((mapping, BackendError::UnmappingFailed));
        }
        Ok(PhysicalPage {
            handle: mapping.handle,
            page_bytes: mapping.page_bytes,
            _state: PhantomData,
        })
    }

    fn set_access(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        let access = rw_access(self.device);
        // SAFETY: `mapping.ptr` is mapped for `mapping.page_bytes` on `self.device`.
        unsafe {
            check(sys::cuMemSetAccess(
                mapping.ptr,
                mapping.page_bytes,
                &access,
                1,
            ))
        }
        .map_err(|_| BackendError::AccessFailed)
    }

    fn clear(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        // SAFETY: `mapping.ptr` is mapped and accessible for `mapping.page_bytes`.
        unsafe { check(sys::cuMemsetD8_v2(mapping.ptr, 0, mapping.page_bytes)) }
            .map_err(|_| BackendError::ClearFailed)
    }

    fn write_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError> {
        VmmContext::write_bytes(self, reservation, offset, data)
            .map_err(|_| BackendError::WriteFailed)
    }

    fn read_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, BackendError> {
        VmmContext::read_bytes(self, reservation, offset, length)
            .map_err(|_| BackendError::ReadFailed)
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        // SAFETY: `self._ctx` is the active primary CUDA context on `self.device`.
        unsafe { check(sys::cuCtxSynchronize()) }.map_err(|_| BackendError::SynchronizationFailed)
    }

    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)> {
        // SAFETY: `page.handle` is an unmapped `cuMemCreate` allocation owned by `page`.
        let res = unsafe { check(sys::cuMemRelease(page.handle)) };
        if res.is_err() {
            return Err((page, BackendError::PageReleaseFailed));
        }
        std::mem::forget(page);
        Ok(())
    }

    fn free(
        &mut self,
        reservation: Self::Reservation,
    ) -> Result<(), (Self::Reservation, BackendError)> {
        // SAFETY: `reservation.base` was reserved for `reservation.reserved_bytes` and has no
        // remaining mappings per `PageBackend::free` contract.
        let res = unsafe {
            check(sys::cuMemAddressFree(
                reservation.base,
                reservation.reserved_bytes,
            ))
        };
        if res.is_err() {
            return Err((reservation, BackendError::ReservationFreeFailed));
        }
        std::mem::forget(reservation);
        Ok(())
    }
}

impl PageBackend for VmmContext {
    type Reservation = VaReservation;
    type Page = PhysicalPage<Dirty>;
    type Mapping = CudaMapping;
    type Address = sys::CUdeviceptr;

    fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError> {
        self.reserve_va(bytes)
            .map_err(|_| BackendError::ReservationFailed)
    }

    fn create_page(&mut self) -> Result<Self::Page, BackendError> {
        self.alloc_page()
            .map_err(|_| BackendError::AllocationFailed)
    }

    fn map(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        page: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)> {
        if !offset.is_multiple_of(self.page_bytes)
            || offset
                .checked_add(self.page_bytes)
                .is_none_or(|end| end > reservation.reserved_bytes)
        {
            return Err((page, BackendError::MappingFailed));
        }
        let ptr = reservation.base + offset as u64;
        // SAFETY: `offset` is page-aligned and `[offset, offset + page_bytes)` lies inside
        // `reservation.reserved_bytes`. On failure `page` is returned intact to the caller.
        let res = unsafe { check(sys::cuMemMap(ptr, page.page_bytes, 0, page.handle, 0)) };
        if res.is_err() {
            return Err((page, BackendError::MappingFailed));
        }
        let handle = page.handle;
        let page_bytes = page.page_bytes;
        std::mem::forget(page);
        Ok(CudaMapping {
            ptr,
            handle,
            page_bytes,
        })
    }

    fn unmap(&mut self, mapping: Self::Mapping) -> Result<Self::Page, (Self::Mapping, BackendError)> {
        // SAFETY: `mapping` represents a live mapping of `mapping.page_bytes` at `mapping.ptr`.
        let res = unsafe { check(sys::cuMemUnmap(mapping.ptr, mapping.page_bytes)) };
        if res.is_err() {
            return Err((mapping, BackendError::UnmappingFailed));
        }
        Ok(PhysicalPage {
            handle: mapping.handle,
            page_bytes: mapping.page_bytes,
            _state: PhantomData,
        })
    }

    fn set_access(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        let access = rw_access(self.device);
        // SAFETY: `mapping.ptr` is mapped for `mapping.page_bytes` on `self.device`.
        unsafe { check(sys::cuMemSetAccess(mapping.ptr, mapping.page_bytes, &access, 1)) }
            .map_err(|_| BackendError::AccessFailed)
    }

    fn clear(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        // SAFETY: `mapping.ptr` is mapped and accessible for `mapping.page_bytes`.
        unsafe { check(sys::cuMemsetD8_v2(mapping.ptr, 0, mapping.page_bytes)) }
            .map_err(|_| BackendError::ClearFailed)
    }

    fn write_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError> {
        VmmContext::write_bytes(self, reservation, offset, data)
            .map_err(|_| BackendError::WriteFailed)
    }

    fn read_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, BackendError> {
        VmmContext::read_bytes(self, reservation, offset, length)
            .map_err(|_| BackendError::ReadFailed)
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        // SAFETY: `self._ctx` is the active primary CUDA context on `self.device`.
        unsafe { check(sys::cuCtxSynchronize()) }.map_err(|_| BackendError::SynchronizationFailed)
    }

    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)> {
        // SAFETY: `page.handle` is an unmapped `cuMemCreate` allocation owned by `page`.
        let res = unsafe { check(sys::cuMemRelease(page.handle)) };
        if res.is_err() {
            return Err((page, BackendError::PageReleaseFailed));
        }
        std::mem::forget(page);
        Ok(())
    }

    fn free(
        &mut self,
        reservation: Self::Reservation,
    ) -> Result<(), (Self::Reservation, BackendError)> {
        // SAFETY: `reservation.base` was reserved for `reservation.reserved_bytes` and has no
        // remaining mappings per `PageBackend::free` contract.
        let res = unsafe {
            check(sys::cuMemAddressFree(
                reservation.base,
                reservation.reserved_bytes,
            ))
        };
        if res.is_err() {
            return Err((reservation, BackendError::ReservationFreeFailed));
        }
        std::mem::forget(reservation);
        Ok(())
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

fn rw_access(device: sys::CUdevice) -> sys::CUmemAccessDesc {
    // SAFETY: `CUmemAccessDesc` is a plain C POD struct where all-zeroes is valid.
    let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
    access.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access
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
        let page = vmm.scrub_page(vmm.alloc_page()?)?;
        let mapped = vmm.map_page(&mut va, 0, page)?;
        println!(
            "mapped 1 page ({} bytes) at 0x{:x}",
            mapped.page_bytes, va.base
        );
        let _page_back = vmm.unmap_page(&mut va, mapped)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn scrub_zeroes_dirty_page_before_reuse() -> Result<(), String> {
        let vmm = VmmContext::new(0)?;
        let mut va_a = vmm.reserve_va(vmm.page_bytes())?;
        let mut va_c = vmm.reserve_va(vmm.page_bytes())?;

        // Request A writes secret KV bytes into a clean physical page.
        let clean = vmm.scrub_page(vmm.alloc_page()?)?;
        let mapped_a = vmm.map_page(&mut va_a, 0, clean)?;
        let secret = b"SECRET_KV_TOKEN_DATA";
        vmm.write_bytes(&va_a, 0, secret)?;
        assert_eq!(vmm.read_bytes(&va_a, 0, secret.len())?, secret);

        // Retire A -> Dirty -> scrub -> Clean -> map into Request C.
        let dirty_back = vmm.unmap_page(&mut va_a, mapped_a)?;
        let clean_again = vmm.scrub_page(dirty_back)?;
        let mapped_c = vmm.map_page(&mut va_c, 0, clean_again)?;
        let read_c = vmm.read_bytes(&va_c, 0, secret.len())?;
        assert_eq!(read_c, vec![0_u8; secret.len()]);
        println!("Request C read {} zeroed bytes after scrub!", read_c.len());

        let _ = vmm.unmap_page(&mut va_c, mapped_c)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn multi_request_growth_and_scrub_isolation() -> Result<(), String> {
        let vmm = VmmContext::new(0)?;
        let page = vmm.page_bytes();
        let mut va_a = vmm.reserve_va(2 * page)?;
        let mut va_b = vmm.reserve_va(page)?;
        let mut va_c = vmm.reserve_va(page)?;

        // Map page 0 for Request A and Request B, then grow Request A across the 2 MiB boundary.
        let m_a0 = vmm.map_page(&mut va_a, 0, vmm.scrub_page(vmm.alloc_page()?)?)?;
        let m_b0 = vmm.map_page(&mut va_b, 0, vmm.scrub_page(vmm.alloc_page()?)?)?;
        let m_a1 = vmm.map_page(&mut va_a, page, vmm.scrub_page(vmm.alloc_page()?)?)?;

        let b_secret = b"REQ_B_ISOLATED";
        vmm.write_bytes(&va_b, 0, b_secret)?;

        let cross_boundary = b"CROSS_PAGE_BOUNDARY";
        let cross_off = page - 5;
        vmm.write_bytes(&va_a, cross_off, cross_boundary)?;
        assert_eq!(
            vmm.read_bytes(&va_a, cross_off, cross_boundary.len())?,
            cross_boundary
        );

        // Retire A -> scrub page 0 -> reuse in C; verify C reads zeros and B is untouched.
        let dirty_a0 = vmm.unmap_page(&mut va_a, m_a0)?;
        let _ = vmm.unmap_page(&mut va_a, m_a1)?;
        let m_c0 = vmm.map_page(&mut va_c, 0, vmm.scrub_page(dirty_a0)?)?;
        assert_eq!(vmm.read_bytes(&va_c, 0, 32)?, vec![0_u8; 32]);
        assert_eq!(vmm.read_bytes(&va_b, 0, b_secret.len())?, b_secret);

        let _ = vmm.unmap_page(&mut va_b, m_b0)?;
        let _ = vmm.unmap_page(&mut va_c, m_c0)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn cache_manager_runs_on_rtx4060() -> Result<(), String> {
        use crate::cache::CacheManager;

        let vmm = VmmContext::new(0)?;
        let page = vmm.page_bytes();
        let mut mgr = CacheManager::new(vmm);

        let req_a = mgr.create_request(2 * page).map_err(|e| format!("{e:?}"))?;
        mgr.prepare(req_a, 2 * page).map_err(|e| format!("{e:?}"))?;

        let payload = vec![0xAB_u8; 64];
        mgr.write(req_a, &payload).map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            mgr.read(req_a, 0, payload.len())
                .map_err(|e| format!("{e:?}"))?,
            payload
        );

        mgr.release_request(req_a).map_err(|e| format!("{e:?}"))?;
        let req_b = mgr.create_request(page).map_err(|e| format!("{e:?}"))?;
        mgr.prepare(req_b, page).map_err(|e| format!("{e:?}"))?;
        mgr.shutdown().map_err(|e| format!("{e:?}"))?;
        println!("CacheManager<VmmContext> end-to-end lifecycle passed on RTX 4060!");
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn multi_request_growth_and_scrub_isolation() -> Result<(), String> {
        let vmm = VmmContext::new(0)?;
        let page = vmm.page_bytes();
        let mut va_a = vmm.reserve_va(2 * page)?;
        let mut va_b = vmm.reserve_va(page)?;
        let mut va_c = vmm.reserve_va(page)?;

        // Map page 0 for Request A and Request B, then grow Request A across the 2 MiB boundary.
        let m_a0 = vmm.map_page(&mut va_a, 0, vmm.scrub_page(vmm.alloc_page()?)?)?;
        let m_b0 = vmm.map_page(&mut va_b, 0, vmm.scrub_page(vmm.alloc_page()?)?)?;
        let m_a1 = vmm.map_page(&mut va_a, page, vmm.scrub_page(vmm.alloc_page()?)?)?;

        let b_secret = b"REQ_B_ISOLATED";
        vmm.write_bytes(&va_b, 0, b_secret)?;

        let cross_boundary = b"CROSS_PAGE_BOUNDARY";
        let cross_off = page - 5;
        vmm.write_bytes(&va_a, cross_off, cross_boundary)?;
        assert_eq!(
            vmm.read_bytes(&va_a, cross_off, cross_boundary.len())?,
            cross_boundary
        );

        // Retire A -> scrub page 0 -> reuse in C; verify C reads zeros and B is untouched.
        let dirty_a0 = vmm.unmap_page(&mut va_a, m_a0)?;
        let _ = vmm.unmap_page(&mut va_a, m_a1)?;
        let m_c0 = vmm.map_page(&mut va_c, 0, vmm.scrub_page(dirty_a0)?)?;
        assert_eq!(vmm.read_bytes(&va_c, 0, 32)?, vec![0_u8; 32]);
        assert_eq!(vmm.read_bytes(&va_b, 0, b_secret.len())?, b_secret);

        let _ = vmm.unmap_page(&mut va_b, m_b0)?;
        let _ = vmm.unmap_page(&mut va_c, m_c0)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn cache_manager_runs_on_rtx4060() -> Result<(), String> {
        use crate::cache::CacheManager;

        let vmm = VmmContext::new(0)?;
        let page = vmm.page_bytes();
        let mut mgr = CacheManager::new(vmm);

        let req_a = mgr
            .create_request(2 * page)
            .map_err(|e| format!("{e:?}"))?;
        mgr.prepare(req_a, 2 * page).map_err(|e| format!("{e:?}"))?;

        let payload = vec![0xAB_u8; 64];
        mgr.write(req_a, &payload).map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            mgr.read(req_a, 0, payload.len())
                .map_err(|e| format!("{e:?}"))?,
            payload
        );

        mgr.release_request(req_a).map_err(|e| format!("{e:?}"))?;
        let req_b = mgr.create_request(page).map_err(|e| format!("{e:?}"))?;
        mgr.prepare(req_b, page).map_err(|e| format!("{e:?}"))?;
        mgr.shutdown().map_err(|e| format!("{e:?}"))?;
        println!("CacheManager<VmmContext> end-to-end lifecycle passed on RTX 4060!");
        Ok(())
    }
}
