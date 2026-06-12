//! Progress indicators for long-running operations

use indicatif::{ProgressBar, ProgressStyle};
use std::time::Duration;

/// Create a spinner for indeterminate operations
pub fn create_spinner(message: &str) -> ProgressBar {
    let spinner = ProgressBar::new_spinner();
    spinner.set_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.cyan} {msg}")
            .expect("Invalid template"),
    );
    spinner.set_message(message.to_string());
    spinner.enable_steady_tick(Duration::from_millis(100));
    spinner
}

/// Create a progress bar for downloads/transfers
pub fn create_download_bar(total_size: u64) -> ProgressBar {
    let bar = ProgressBar::new(total_size);
    bar.set_style(
        ProgressStyle::default_bar()
            .template("{msg}\n[{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")
            .expect("Invalid template")
            .progress_chars("#>-"),
    );
    bar
}

/// Create a progress bar for multi-step processes
pub fn create_multi_step_bar(total_steps: u64, message: &str) -> ProgressBar {
    let bar = ProgressBar::new(total_steps);
    bar.set_style(
        ProgressStyle::default_bar()
            .template("{msg} [{bar:40.green/yellow}] {pos}/{len}")
            .expect("Invalid template")
            .progress_chars("=>-"),
    );
    bar.set_message(message.to_string());
    bar
}

/// Finish a progress bar with a success message
pub fn finish_with_success(bar: &ProgressBar, message: &str) {
    bar.finish_with_message(format!("✓ {}", message));
}

/// Finish a progress bar with an error message
pub fn finish_with_error(bar: &ProgressBar, message: &str) {
    bar.finish_with_message(format!("✗ {}", message));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_progress_creation() {
        let spinner = create_spinner("Testing...");
        spinner.finish();

        let download = create_download_bar(1000);
        download.finish();

        let multi = create_multi_step_bar(5, "Steps");
        multi.finish();
    }
}
