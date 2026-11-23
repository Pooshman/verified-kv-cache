#![allow(unexpected_cfgs)]
#![cfg_attr(flux, feature(step_trait))]

#[forbid(unsafe_code)]
pub mod backend;
#[forbid(unsafe_code)]
pub mod cache;
#[forbid(unsafe_code)]
mod util;

#[cfg(all(test, feature = "cuda"))]
mod vmm;
