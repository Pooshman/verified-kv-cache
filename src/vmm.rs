//! Trusted CUDA driver calls for the single-context KV cache.

use crate::backend::{BackendError, PageBackend};
use cudarc::driver::sys;

pub struct VmmContext {
    device: sys::CUdevice,
    _ctx: sys::CUcontext,
    page_bytes: usize,
}

pub struct VaReservation {
    base: sys::CUdeviceptr,
    bytes: usize,
}

impl VaReservation {
    fn ptr_at(&self, offset: usize, bytes: usize) -> Option<sys::CUdeviceptr> {
        let end = offset.checked_add(bytes)?;
        (end <= self.bytes).then(|| self.base + offset as u64)
    }
}

pub struct CudaPage(sys::CUmemGenericAllocationHandle);

pub struct CudaMapping {
    ptr: sys::CUdeviceptr,
    page: CudaPage,
}

impl VmmContext {
    /// Keeps the device's primary context retained for the process.
    /// Use this backend on the constructing thread with that context current.
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        // SAFETY: All outputs are valid stack locals. The driver validates the device.
        unsafe {
            check(sys::cuInit(0))?;
            let mut device = 0;
            check(sys::cuDeviceGet(&mut device, device_ordinal))?;
            let mut page_bytes = 0;
            let minimum = sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM;
            let prop = alloc_prop(device);
            let result = sys::cuMemGetAllocationGranularity(&mut page_bytes, &prop, minimum);
            check(result)?;
            let mut ctx = std::ptr::null_mut();
            check(sys::cuDevicePrimaryCtxRetain(&mut ctx, device))?;
            check(sys::cuCtxSetCurrent(ctx))?;
            Ok(Self {
                device,
                _ctx: ctx,
                page_bytes,
            })
        }
    }
}

impl PageBackend for VmmContext {
    type Reservation = VaReservation;
    type Page = CudaPage;
    type Mapping = CudaMapping;
    type Address = sys::CUdeviceptr;

    fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    fn reserve(&mut self, bytes: usize) -> Result<Self::Reservation, BackendError> {
        if bytes == 0 || !bytes.is_multiple_of(self.page_bytes) {
            return Err(BackendError::ReservationFailed);
        }
        let mut base = 0;
        // SAFETY: The size is page-aligned and base is a valid output pointer.
        unsafe { check(sys::cuMemAddressReserve(&mut base, bytes, 0, 0, 0)) }
            .map_err(|_| BackendError::ReservationFailed)?;
        Ok(VaReservation { base, bytes })
    }

    fn address(&self, reservation: &Self::Reservation) -> Self::Address {
        reservation.base
    }

    fn create_page(&mut self) -> Result<Self::Page, BackendError> {
        let prop = alloc_prop(self.device);
        let mut handle = 0;
        // SAFETY: The size is the device granularity and handle is a valid output pointer.
        let result = unsafe { sys::cuMemCreate(&mut handle, self.page_bytes, &prop, 0) };
        check(result).map_err(|_| BackendError::AllocationFailed)?;
        Ok(CudaPage(handle))
    }

    fn map(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        page: Self::Page,
    ) -> Result<Self::Mapping, (Self::Page, BackendError)> {
        let Some(ptr) = reservation
            .ptr_at(offset, self.page_bytes)
            .filter(|_| offset.is_multiple_of(self.page_bytes))
        else {
            return Err((page, BackendError::MappingFailed));
        };
        // SAFETY: The aligned range lies within the reservation and page owns its handle.
        let result = unsafe { check(sys::cuMemMap(ptr, self.page_bytes, 0, page.0, 0)) };
        match result {
            Ok(()) => Ok(CudaMapping { ptr, page }),
            Err(_) => Err((page, BackendError::MappingFailed)),
        }
    }

    fn set_access(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        let access = rw_access(self.device);
        // SAFETY: The mapping is live and access points to one valid descriptor.
        let result = unsafe { sys::cuMemSetAccess(mapping.ptr, self.page_bytes, &access, 1) };
        check(result).map_err(|_| BackendError::AccessFailed)
    }

    fn clear(&mut self, mapping: &Self::Mapping) -> Result<(), BackendError> {
        // SAFETY: The caller granted access to the entire mapped page.
        let result = unsafe { sys::cuMemsetD8_v2(mapping.ptr, 0, self.page_bytes) };
        check(result).map_err(|_| BackendError::ClearFailed)
    }

    fn unmap(
        &mut self,
        mapping: Self::Mapping,
    ) -> Result<Self::Page, (Self::Mapping, BackendError)> {
        // SAFETY: The mapping is live and the caller has drained any outstanding work.
        match unsafe { check(sys::cuMemUnmap(mapping.ptr, self.page_bytes)) } {
            Ok(()) => Ok(mapping.page),
            Err(_) => Err((mapping, BackendError::UnmappingFailed)),
        }
    }

    fn write_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError> {
        let ptr = reservation
            .ptr_at(offset, data.len())
            .ok_or(BackendError::WriteFailed)?;
        // SAFETY: Data is a valid slice and the caller prepared the checked device range.
        unsafe { check(sys::cuMemcpyHtoD_v2(ptr, data.as_ptr().cast(), data.len())) }
            .map_err(|_| BackendError::WriteFailed)
    }

    fn read_bytes(
        &mut self,
        reservation: &Self::Reservation,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, BackendError> {
        let ptr = reservation
            .ptr_at(offset, length)
            .ok_or(BackendError::ReadFailed)?;
        let mut data = vec![0_u8; length];
        // SAFETY: Data has length writable bytes and the caller prepared the checked range.
        unsafe { check(sys::cuMemcpyDtoH_v2(data.as_mut_ptr().cast(), ptr, length)) }
            .map_err(|_| BackendError::ReadFailed)?;
        Ok(data)
    }

    fn wait(&mut self) -> Result<(), BackendError> {
        // SAFETY: The backend's primary CUDA context is current on this thread.
        unsafe { check(sys::cuCtxSynchronize()) }.map_err(|_| BackendError::SynchronizationFailed)
    }

    fn release(&mut self, page: Self::Page) -> Result<(), (Self::Page, BackendError)> {
        // SAFETY: Page owns an unmapped allocation.
        unsafe { check(sys::cuMemRelease(page.0)) }
            .map_err(|_| (page, BackendError::PageReleaseFailed))
    }

    fn free(&mut self, reservation: VaReservation) -> Result<(), (VaReservation, BackendError)> {
        // SAFETY: The caller removed all mappings from this owned reservation.
        unsafe { check(sys::cuMemAddressFree(reservation.base, reservation.bytes)) }
            .map_err(|_| (reservation, BackendError::ReservationFreeFailed))
    }
}

fn check(result: sys::CUresult) -> Result<(), String> {
    result
        .result()
        .map_err(|_| format!("CUDA operation failed: {result:?}"))
}

fn alloc_prop(device: sys::CUdevice) -> sys::CUmemAllocationProp {
    // SAFETY: Zero initializes the unused CUDA flags and pointers.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop
}

fn rw_access(device: sys::CUdevice) -> sys::CUmemAccessDesc {
    // SAFETY: Every field is zero-initializable and is set below.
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
    fn reserve_and_free_va() -> Result<(), String> {
        let mut vmm = VmmContext::new(0)?;
        let size = 2 * vmm.page_bytes();
        let reservation = vmm.reserve(size).map_err(|error| error.to_string())?;
        let base = vmm.address(&reservation);
        assert_ne!(base, 0);
        assert_eq!(base as usize % vmm.page_bytes(), 0);
        vmm.free(reservation)
            .map_err(|(_, error)| error.to_string())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn unmap_uninitialized_page() -> Result<(), String> {
        let mut vmm = VmmContext::new(0)?;
        let reservation = vmm
            .reserve(vmm.page_bytes())
            .map_err(|error| error.to_string())?;
        let page = vmm.create_page().map_err(|error| error.to_string())?;
        let mapping = vmm
            .map(&reservation, 0, page)
            .map_err(|(_, error)| error.to_string())?;
        let page = vmm.unmap(mapping).map_err(|(_, error)| error.to_string())?;
        vmm.release(page).map_err(|(_, error)| error.to_string())?;
        vmm.free(reservation)
            .map_err(|(_, error)| error.to_string())
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU and CUDA driver"]
    fn multi_request_growth_and_scrub_isolation() -> Result<(), Box<dyn std::error::Error>> {
        use crate::cache::CacheManager;

        let mut cache = CacheManager::new(VmmContext::new(0)?);
        let page = cache.page_bytes();
        let request_a = cache.create_request(2 * page)?;
        let request_b = cache.create_request(page)?;
        cache.prepare(request_a, page)?;
        cache.prepare(request_b, page)?;
        cache.prepare(request_a, 2 * page)?;

        let tenant_b_data = b"REQ_B_ISOLATED";
        cache.write(request_b, tenant_b_data)?;

        let mut tenant_a_data = vec![0xAB_u8; page - 5];
        tenant_a_data.extend_from_slice(b"CROSS_PAGE_BOUNDARY");
        cache.write(request_a, &tenant_a_data)?;
        assert_eq!(
            cache.read(request_a, 0, tenant_a_data.len())?,
            tenant_a_data
        );

        cache.release_request(request_a)?;
        let request_c = cache.create_request(2 * page)?;
        cache.prepare(request_c, 2 * page)?;
        let view = cache.view(request_c)?;
        assert_eq!(view.prepared(), 2 * page);
        let mut scrubbed = vec![0xFF_u8; view.prepared()];
        // SAFETY: The view holds the prepared range live and the host buffer is writable.
        unsafe {
            check(sys::cuMemcpyDtoH_v2(
                scrubbed.as_mut_ptr().cast(),
                view.address(),
                scrubbed.len(),
            ))?;
        }
        assert_eq!(scrubbed, vec![0; 2 * page]);
        assert_eq!(
            cache.read(request_b, 0, tenant_b_data.len())?,
            tenant_b_data
        );
        cache.shutdown()?;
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
}
