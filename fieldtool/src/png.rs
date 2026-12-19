//! A PNG writer with no dependencies: 8-bit RGB, pixels stored without compression.
//!
//! A PNG is a signature and chunks; each chunk is a length, a four-letter type, data and a CRC-32 of
//! type and data. The pixel data is a zlib stream; "stored" deflate blocks (up to 65,535 bytes each)
//! carry the bytes as they are, with an Adler-32 checksum at the end.

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for byte in data {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + *byte as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    b << 16 | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// `rgb` holds width * height * 3 bytes, top row first.
pub fn encode(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3, "three bytes per pixel");
    // Each row is preceded by a filter byte; 0 means the row is stored as it is.
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for row in rgb.chunks(width * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        zlib.push((i + 1 == blocks.len()) as u8); // 1 marks the last block; type 00 is "stored"
        zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut header = Vec::new();
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&(height as u32).to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]); // 8 bits per channel, RGB, no interlace
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums_match_their_published_check_values() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn a_small_picture_has_the_three_chunks_in_order() {
        let png = encode(2, 1, &[255, 0, 0, 0, 0, 255]);
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[16..24], &[0, 0, 0, 2, 0, 0, 0, 1]);
        let idat = 8 + 12 + 13;
        assert_eq!(&png[idat + 4..idat + 8], b"IDAT");
        // zlib header, one final stored block of 7 bytes (filter byte and two pixels), then Adler-32
        assert_eq!(&png[idat + 8..idat + 15], &[0x78, 0x01, 1, 7, 0, 0xf8, 0xff]);
        assert_eq!(&png[idat + 15..idat + 22], &[0, 255, 0, 0, 0, 0, 255]);
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        assert_eq!(&png[png.len() - 4..], &crc32(b"IEND").to_be_bytes());
    }

    #[test]
    fn a_large_picture_is_split_into_blocks_of_at_most_65535_bytes() {
        let (w, h) = (300, 200);
        let png = encode(w, h, &vec![7u8; w * h * 3]);
        let raw = h * (1 + w * 3);
        let blocks = raw.div_ceil(65_535);
        assert_eq!(png.len(), 8 + (12 + 13) + (12 + 2 + blocks * 5 + raw + 4) + 12);
    }
}
