use bindings_generat::sources;
use std::fs;
use tempfile::TempDir;

#[test]
fn test_prepare_source_directory() {
    let temp_dir = TempDir::new().unwrap();
    let source_dir = temp_dir.path().join("source");
    fs::create_dir(&source_dir).unwrap();

    // Create a dummy header file
    fs::write(source_dir.join("test.h"), "// test header").unwrap();

    let prepared = sources::prepare_source(source_dir.to_str().unwrap()).unwrap();
    assert_eq!(prepared.path(), &source_dir);
    assert!(!prepared.is_temporary);
}

#[test]
fn test_prepare_source_invalid_path() {
    let result = sources::prepare_source("/nonexistent/path/that/does/not/exist");
    assert!(result.is_err());
}

#[test]
fn test_extract_filename_from_url() {
    // Placeholder for testing URL filename extraction
    // The extract_filename_from_url function is private to archives module
}

/// Build a `.tar.gz` holding `lib-1.0/include/lib.h`.
fn make_tar_gz() -> Vec<u8> {
    let enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut builder = tar::Builder::new(enc);
    let content = b"// header\nint lib_add(int a, int b);\n";
    let mut header = tar::Header::new_gnu();
    header.set_size(content.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    builder
        .append_data(&mut header, "lib-1.0/include/lib.h", &content[..])
        .unwrap();
    builder.into_inner().unwrap().finish().unwrap()
}

#[test]
fn test_download_from_url() {
    use std::io::{BufRead, BufReader, Write};

    let archive = make_tar_gz();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/lib-1.0.tar.gz", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        // Serve any number of attempts (the downloader retries) until told to stop.
        listener.set_nonblocking(false).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        loop {
            let mut h = String::new();
            reader.read_line(&mut h).unwrap();
            if h == "\r\n" || h.is_empty() {
                break;
            }
        }
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            archive.len()
        )
        .unwrap();
        stream.write_all(&archive).unwrap();
    });

    let prepared = sources::prepare_source(&url).unwrap();
    server.join().unwrap();

    assert!(prepared.is_temporary);
    let header = prepared.path().join("include").join("lib.h");
    assert!(
        header.is_file(),
        "expected {} to exist after download and extract",
        header.display()
    );
    assert!(fs::read_to_string(header).unwrap().contains("lib_add"));

    // Dropping the prepared source removes the whole temporary tree.
    let extracted = prepared.path().clone();
    drop(prepared);
    assert!(
        !extracted.exists(),
        "temporary tree should be removed on drop"
    );
}
