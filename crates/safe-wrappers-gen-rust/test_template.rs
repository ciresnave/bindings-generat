use safe_wrappers_gen_rust::generator::templates; fn main() { let loader = templates::runtime_loader("test_lib"); println!("{}", loader); }
