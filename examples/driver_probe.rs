use cudarc::driver::sys;
use std::ffi::CStr;

fn check(result: sys::CUresult) -> Result<(), String> {
    if result == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA operation failed: {result:?}"))
    }
}

fn main() -> Result<(), String> {
    // SAFETY: CUDA initializes its driver; all subsequent outputs point to live local values.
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
