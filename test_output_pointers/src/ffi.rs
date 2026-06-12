// Auto-generated dynamic FFI shim for testlib
#![allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]

#[derive(Debug)]
    pub enum Error {
        NullPointer,
        InvalidParameter,
        Specific(String),
    }
#[path = "ffi_bindings.rs"]
mod ffi_bindings;
pub use ffi_bindings::*;

// Re-export Rust primitives and C FFI types for consistency

use once_cell::sync::OnceCell;
use libloading::Library;
use libloading::Symbol;
use std::env;

static LIB: OnceCell<Library> = OnceCell::new();

fn find_library_path() -> String {
    if let Ok(p) = env::var("BINDINGS_GENERAT_LIBRARY") {
        return p;
    }
    #[cfg(target_os = "windows")]
    return format!("{}.dll", "testlib");
    #[cfg(target_os = "macos")]
    return format!("lib{}.dylib", "testlib");
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    return format!("lib{}.so", "testlib");
}

pub fn get_lib() -> &'static Library {
    LIB.get_or_init(|| {
        let path = find_library_path();
        unsafe { Library::new(path).expect("Failed to load shared library") }
    })
}

type testFunc1_fn = unsafe extern "C" fn(dsts: *mut *const std::os::raw::c_void) -> ();
pub unsafe fn testFunc1(dsts: *mut *const std::os::raw::c_void) -> () {
    let sym: Symbol<testFunc1_fn> = unsafe { get_lib().get(b"testFunc1\0").expect("Missing symbol") };
    unsafe { (*sym)(dsts) }
}

type testFunc2_fn = unsafe extern "C" fn(dependencies_out: *const *mut Node) -> ();
pub unsafe fn testFunc2(dependencies_out: *const *mut Node) -> () {
    let sym: Symbol<testFunc2_fn> = unsafe { get_lib().get(b"testFunc2\0").expect("Missing symbol") };
    unsafe { (*sym)(dependencies_out) }
}

type testFunc3_fn = unsafe extern "C" fn(paramsarray: *const Params) -> ();
pub unsafe fn testFunc3(paramsarray: *const Params) -> () {
    let sym: Symbol<testFunc3_fn> = unsafe { get_lib().get(b"testFunc3\0").expect("Missing symbol") };
    unsafe { (*sym)(paramsarray) }
}

