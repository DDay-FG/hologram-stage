//! Quilt composition. View 0 is the leftmost camera and sits in the bottom-left tile;
//! views run left to right, then bottom to top.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

/// Largest quilt edge accepted, in pixels. Guards against absurd allocations.
const MAX_EDGE: u64 = 16_384;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    pub cols: u32,
    pub rows: u32,
    pub tile_w: u32,
    pub tile_h: u32,
}

impl Layout {
    pub fn new(cols: u32, rows: u32, tile_w: u32, tile_h: u32) -> Result<Self, String> {
        let layout = Layout { cols, rows, tile_w, tile_h };
        let (w, h) = (cols as u64 * tile_w as u64, rows as u64 * tile_h as u64);
        if cols == 0 || rows == 0 || tile_w == 0 || tile_h == 0 || w > MAX_EDGE || h > MAX_EDGE {
            return Err(format!("unsupported quilt layout {cols}x{rows} of {tile_w}x{tile_h} tiles"));
        }
        Ok(layout)
    }

    pub fn views(&self) -> u32 {
        self.cols * self.rows
    }

    pub fn width(&self) -> u32 {
        self.cols * self.tile_w
    }

    pub fn height(&self) -> u32 {
        self.rows * self.tile_h
    }

    /// Top-left pixel of a view's tile in a top-down image.
    pub fn origin(&self, view: u32) -> (u32, u32) {
        let (col, row) = (view % self.cols, view / self.cols);
        (col * self.tile_w, (self.rows - 1 - row) * self.tile_h)
    }

    fn blank(&self) -> Vec<u8> {
        vec![0; self.width() as usize * self.height() as usize * 3]
    }

    /// Copies one top-down RGB tile into the quilt.
    fn blit(&self, quilt: &mut [u8], view: u32, tile: &[u8]) {
        let (x0, y0) = self.origin(view);
        let row_bytes = self.tile_w as usize * 3;
        let stride = self.width() as usize * 3;
        for (y, row) in tile.chunks_exact(row_bytes).enumerate() {
            let start = (y0 as usize + y) * stride + x0 as usize * 3;
            quilt[start..start + row_bytes].copy_from_slice(row);
        }
    }
}

fn read_tile(path: &Path, layout: &Layout) -> Result<Vec<u8>, String> {
    let name = path.display();
    let file = File::open(path).map_err(|e| format!("cannot open {name}: {e}"))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| format!("cannot decode {name}: {e}"))?;
    // Check the size from the header before allocating for the pixels.
    let (width, height) = (reader.info().width, reader.info().height);
    if (width, height) != (layout.tile_w, layout.tile_h) {
        return Err(format!("{name} is {width}x{height}, expected {}x{}", layout.tile_w, layout.tile_h));
    }
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("cannot decode {name}: {e}"))?;
    let data = &buf[..info.buffer_size()];
    let rgb = match info.color_type {
        png::ColorType::Rgb => data.to_vec(),
        png::ColorType::Rgba => data.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(),
        png::ColorType::Grayscale => data.iter().flat_map(|&v| [v, v, v]).collect(),
        png::ColorType::GrayscaleAlpha => data.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0]]).collect(),
        png::ColorType::Indexed => return Err(format!("{name} uses an unexpanded palette")),
    };
    Ok(rgb)
}

/// Writes through a temporary file so a failed write never leaves a truncated image behind.
pub fn write_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let name = path.display();
    let failed = |e: &dyn std::fmt::Display| format!("cannot write {name}: {e}");
    let partial = path.with_extension("png.part");
    let file = File::create(&partial).map_err(|e| failed(&e))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let written = encoder
        .write_header()
        .and_then(|mut writer| writer.write_image_data(rgb).and_then(|_| writer.finish()))
        .map_err(|e| failed(&e))
        .and_then(|_| std::fs::rename(&partial, path).map_err(|e| failed(&e)));
    if written.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    written
}

/// Composes `view_000.png`, `view_001.png`, ... from `dir` into one quilt PNG.
pub fn compose_dir(dir: &Path, layout: &Layout, out: &Path) -> Result<(), String> {
    let mut quilt = layout.blank();
    for view in 0..layout.views() {
        let tile = read_tile(&dir.join(format!("view_{view:03}.png")), layout)?;
        layout.blit(&mut quilt, view, &tile);
    }
    write_png(out, layout.width(), layout.height(), &quilt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(path: &Path, x: u32, y: u32) -> [u8; 3] {
        let mut reader = png::Decoder::new(BufReader::new(File::open(path).unwrap())).read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).unwrap();
        let i = (y * info.width + x) as usize * 3;
        [buf[i], buf[i + 1], buf[i + 2]]
    }

    #[test]
    fn view_zero_is_bottom_left_and_last_is_top_right() {
        let layout = Layout::new(11, 6, 372, 682).unwrap();
        assert_eq!((layout.width(), layout.height(), layout.views()), (4092, 4092, 66));
        assert_eq!(layout.origin(0), (0, 5 * 682));
        assert_eq!(layout.origin(10), (10 * 372, 5 * 682));
        assert_eq!(layout.origin(11), (0, 4 * 682));
        assert_eq!(layout.origin(65), (10 * 372, 0));
    }

    #[test]
    fn rejects_bad_layouts() {
        assert!(Layout::new(0, 6, 372, 682).is_err());
        assert!(Layout::new(11, 6, 4000, 682).is_err());
    }

    #[test]
    fn composes_tiles_in_quilt_order() {
        let layout = Layout::new(3, 2, 4, 5).unwrap();
        let dir = std::env::temp_dir().join(format!("lkgcore_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for view in 0..layout.views() {
            // Each tile is a flat colour that encodes its view index, with a marked top-left pixel.
            let mut rgb = vec![view as u8 * 10 + 5; 4 * 5 * 3];
            rgb[0] = 255;
            write_png(&dir.join(format!("view_{view:03}.png")), 4, 5, &rgb).unwrap();
        }
        let quilt = dir.join("quilt.png");
        compose_dir(&dir, &layout, &quilt).unwrap();
        assert_eq!(pixel(&quilt, 0, 5), [255, 5, 5], "view 0 starts the bottom row");
        assert_eq!(pixel(&quilt, 5, 9), [15, 15, 15], "view 1 sits right of view 0");
        assert_eq!(pixel(&quilt, 8, 0), [255, 55, 55], "view 5 ends the top row");
        assert!(!dir.join("quilt.png.part").exists(), "no partial file is left behind");

        // A tile of the wrong size is refused, and a missing tile names the file.
        write_png(&dir.join("view_002.png"), 5, 5, &[0; 75]).unwrap();
        assert!(compose_dir(&dir, &layout, &quilt).unwrap_err().contains("expected 4x5"));
        std::fs::remove_file(dir.join("view_002.png")).unwrap();
        assert!(compose_dir(&dir, &layout, &quilt).unwrap_err().contains("view_002.png"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
