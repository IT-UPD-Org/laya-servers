/// Return free glibc pages after a large temporary allocation (model/tokenizer
/// initialization or an oversized host staging buffer). No effect on live weights.
pub fn trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            safe fn malloc_trim(pad: usize) -> i32;
        }
        malloc_trim(0);
    }
}
