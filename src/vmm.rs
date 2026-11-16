use cudarc::driver::sys;
use std::ffi::CStr;

fn check(result: sys::CUresult) -> Result<(), String> {
    if result == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA operation failed: {result:?}"))
    }
}

pub struct VmmContext {
    device: sys::CUdevice, //my CUDA device handle
    ctx: sys::CUcontext, //my CUDA Context (resource manager)
    page_bytes: usize,  //pagesize
}

//user conversation reserving
pub struct VaReservation {
    base: sys::CUdeviceptr, //memory address reserved in virtual space
    reserved_bytes: usize, //size of memory reserved
}

impl Drop for VaReservation { //automatic cleanup of reservation
    fn drop(&mut self) {
        unsafe {
            let _ = sys::cuMemAddressFree(self.base, self.reserved_bytes);
        }
    }
}

impl VmmContext {
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        unsafe {
            //initialize gpu
            check(sys::cuInit(0))?;
            let mut device = 0;
            check(sys::cuDeviceGet(&mut device, device_ordinal))?;
            
            //does gpu device support CUDA VMM?
            let mut vmm = 0;
            check(sys::cuDeviceGetAttribute(
                &mut vmm, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                device,
            ))?;
            if vmm != 1 {
                return Err("Device does not support CUDA VMM".into());
            }

            //?
            let mut ctx = std::ptr::null_mut();
            check(sys::cuDevicePrimaryCtxRetain(&mut ctx, device))?;
            check(sys::cuCtxSetCurrent(ctx))?;

            //?
            let mut prop: sys::CUmemAllocationProp = std::mem::zeroed();
            prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;

            //?
            let mut page_bytes = 0;
            check(sys::cuMemGetAllocationGranularity(
                &mut page_bytes,
                &prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ))?;

            //?
            Ok(Self {
                device,
                ctx,
                page_bytes,
            })
        }
    }

    //?
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    //?
    pub fn reserve_va(&self, reserved_bytes: usize) -> Result<VaReservation, String> {
        if reserved_bytes == 0 || reserved_bytes % self.page_bytes != 0 
        {
            return Err(format!("reserved bytes ({reserved_bytes}) must be a non-zero multiple of {}", self.page_bytes));
        }
        let mut base: sys::CUdeviceptr = 0;
        unsafe {
            check(sys::cuMemAddressReserve(&mut base, reserved_bytes, 0, 0, 0))?;
        }
        Ok(VaReservation {
            base, 
            reserved_bytes,
        })
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and CUDA driver"]
fn driver_supports_vmm() -> Result<(), String> {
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
        let mut properties: sys::CUmemAllocationProp = std::mem::zeroed();
        properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id = device;
        let mut granularity = 0;
        check(sys::cuMemGetAllocationGranularity(
            &mut granularity,
            &properties,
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

#[test] //?
#[ignore = "requires an NVIDIA GPU and CUDA driver"]
fn reserve_va_and_drop() -> Result<(), String> {
    let vmm = VmmContext::new(0)?;
    let size = 2*vmm.page_bytes();
    let res = vmm.reserve_va(size)?;
    println!("reserved {} bytes at 0x{:x}", res.reserved_bytes, res.base);
    assert_ne!(res.base, 0);
    assert_eq!(res.base as usize % vmm.page_bytes(), 0);
    Ok(())
}
