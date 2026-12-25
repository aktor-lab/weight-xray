use std::io::{Cursor, Read};

use weight_xray_rs::{Dtype, Header, Matrix, RankMode, Tensor, analyze, ue8m0};

fn prefix(json: &str) -> Vec<u8> {
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(json.as_bytes());
    bytes
}

#[test]
fn header_leaves_payload_untouched() {
    let json = r#"{"x":{"dtype":"BF16","shape":[2,1],"data_offsets":[0,4]},"__metadata__":{"format":"pt"}}   "#;
    let mut data = prefix(json);
    let offset = data.len() as u64;
    data.extend_from_slice(&[11; 4]);
    let mut stream = Cursor::new(data);
    let header = Header::read(&mut stream).unwrap();
    assert_eq!(stream.position(), offset);
    assert_eq!(header.data_start, offset);
    assert_eq!(
        header.byte_range("x", offset + 4).unwrap(),
        offset..offset + 4
    );
    assert!(header.byte_range("x", offset + 3).is_err());
    assert!(header.byte_range("missing", offset + 4).is_err());
    assert_eq!(header.metadata.unwrap()["format"], "pt");
    let mut rest = Vec::new();
    stream.read_to_end(&mut rest).unwrap();
    assert_eq!(rest, vec![11; 4]);
}

#[test]
fn malformed_headers_and_ranges_fail_closed() {
    let mut truncated = prefix("{}  ");
    truncated.pop();
    let repeated = r#""x":{"dtype":"U8","shape":[],"data_offsets":[0,1]}"#;
    for bytes in [
        vec![0; 7],
        u64::MAX.to_le_bytes().to_vec(),
        truncated,
        prefix("[]"),
        prefix(&format!("{{{repeated},{repeated}}}")),
        prefix(r#"{"x":{"dtype":"F16","shape":[-2],"data_offsets":[0,0]}}"#),
        prefix(r#"{"x":{"dtype":"F16","shape":[2],"data_offsets":[0]}}"#),
    ] {
        assert!(Header::read(bytes.as_slice()).is_err());
    }
    for offsets in ["6,5", "1,18446744073709551615"] {
        let bytes = prefix(&format!(
            r#"{{"x":{{"dtype":"F16","shape":[2],"data_offsets":[{offsets}]}}}}"#
        ));
        assert!(
            Header::read(bytes.as_slice())
                .unwrap()
                .byte_range("x", u64::MAX)
                .is_err()
        );
    }
}

#[test]
fn unaligned_slices_are_borrowed_and_checked() {
    let storage = [17, 0x80, 0x3f, 0x00, 0x80, 12];
    let tensor = Tensor::new(Dtype::BF16, &[1, 2], &storage[1..5]).unwrap();
    assert_eq!(tensor.bytes().as_ptr(), storage[1..].as_ptr());
    let matrix = Matrix::new(tensor, None).unwrap();
    let row: Vec<_> = matrix.row(0).unwrap().map(f32::to_bits).collect();
    assert_eq!(row, [1f32.to_bits(), (-0.0f32).to_bits()]);
    assert!(matrix.row(1).is_err());
    assert!(Tensor::new(Dtype::BF16, &[2, 2], &storage).is_err());
    assert!(Tensor::new(Dtype::F32, &[usize::MAX, 2], &[]).is_err());
    assert!(Tensor::new(Dtype::U8, &[1], &storage).is_err());
    assert!(Matrix::new(Tensor::new(Dtype::F16, &[0, 2], &[]).unwrap(), None).is_err());
    assert!(Matrix::new(Tensor::new(Dtype::F16, &[3], &storage).unwrap(), None).is_err());
}

#[test]
fn all_ue8m0_exponents_and_aliases() {
    let bytes: Vec<u8> = (0..=255).collect();
    for dtype in [Dtype::U8, Dtype::I8, Dtype::E8M0] {
        let tensor = Tensor::new(dtype, &[256], &bytes).unwrap();
        for (code, value) in tensor.values().enumerate() {
            if code == 255 {
                assert!(value.is_nan());
            } else {
                assert_eq!(value as f64, 2f64.powi(code as i32 - 127));
            }
        }
    }
    assert_eq!(ue8m0(0).to_bits(), 0x0040_0000);
    assert_eq!(ue8m0(128), 2.0);
    assert!(ue8m0(254).is_finite());
}

#[test]
fn fp8_edge_encodings() {
    for (dtype, one, highest, max, smallest) in [
        (Dtype::E4M3, 0x38, 0x7e, 448.0, 1.0 / 512.0),
        (Dtype::E5M2, 0x3c, 0x7b, 57344.0, 1.0 / 65536.0),
    ] {
        let bytes = [0x80, 1, one, one | 128, highest, 0xff, 0x7c, 0xfc];
        let x: Vec<_> = Tensor::new(dtype, &[8], &bytes).unwrap().values().collect();
        assert_eq!(x[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(x[1..5], [smallest, 1.0, -1.0, max]);
        assert!(x[5].is_nan());
        if dtype == Dtype::E5M2 {
            assert_eq!(x[6..], [f32::INFINITY, f32::NEG_INFINITY]);
        } else {
            assert_eq!(x[6..], [384.0, -384.0]);
        }
    }
}

#[test]
fn ceiling_blocks_and_unmatched_fallback() {
    for width in [45, 50] {
        let shape = [3, width];
        let bytes = vec![0x38; 3 * width];
        let weight = Tensor::new(Dtype::E4M3, &shape, &bytes).unwrap();
        let scale = Tensor::new(Dtype::I8, &[3, 2], &[126, 128, 128, 125, 0, 255]).unwrap();
        let matrix = Matrix::new(weight, Some(scale)).unwrap();
        let row: Vec<_> = matrix.row(0).unwrap().collect();
        assert_eq!(row[..32], [0.5; 32]);
        assert!(row[32..].iter().all(|&x| x == 2.0));
        let row: Vec<_> = matrix.row(2).unwrap().collect();
        assert_eq!(row[..32], [ue8m0(0); 32]);
        assert!(row[32..].iter().all(|x| x.is_nan()));
        let scale = Tensor::new(Dtype::U8, &[4, 1], &[0; 4]).unwrap();
        let matrix = Matrix::new(weight, Some(scale)).unwrap();
        assert!(!matrix.matched_scale());
        assert!(matrix.row(0).unwrap().all(|x| x == 1.0));
        let stats = analyze(matrix, RankMode::default()).unwrap();
        assert!(!stats.rows.scale_stats.unwrap().matched_shape);
        assert!(stats.rows.near_stats.is_none());
    }
}

#[test]
fn exact_and_effective_masks_remain_distinct() {
    let mut bytes = [0x38; 3 * 65];
    bytes[..65].fill(0x80);
    for row in bytes.as_chunks_mut::<65>().0 {
        row[..32].fill(0);
    }
    let weight = Tensor::new(Dtype::E4M3, &[3, 65], &bytes).unwrap();
    let scales = Tensor::new(Dtype::U8, &[1, 3], &[128, 0, 127]).unwrap();
    let matrix = Matrix::new(weight, Some(scales)).unwrap();
    let d = analyze(matrix, RankMode::Capped(2)).unwrap();
    assert_eq!(d.rows.dead_mask, [true, false, false]);
    assert_eq!(d.rows.neg_zero_elems, 33);
    assert_eq!(d.rows.pos_zero_elems, 96);
    assert_eq!(d.columns.dead_neurons, 32);
    assert_eq!(d.columns.dead_blocks32, 1);
    assert_eq!(d.columns.dead_bytes, 96);
    assert_eq!(d.columns.effective_dead_neurons, 64);
    assert_eq!(d.columns.near_stats.unwrap().rms_lt_thresh, 64);
    assert_eq!(d.corruption.zero_scale_blocks, 1);
    assert!(d.rank.sampled_submatrix);
    assert_eq!(d.rank.stable_rank, 0.0);
    assert_eq!(
        analyze(matrix, RankMode::Exact).unwrap().rank.stable_rank,
        1.0
    );
}

#[test]
fn nonfinite_channels_are_live_but_excluded_from_rank() {
    let bits = [0x7e00u16, 0xfc00, 0x8000, 0x0000, 0x3c00, 0x0000];
    let data: Vec<_> = bits.into_iter().flat_map(u16::to_le_bytes).collect();
    let weight = Tensor::new(Dtype::F16, &[2, 3], &data).unwrap();
    let d = analyze(Matrix::new(weight, None).unwrap(), RankMode::default()).unwrap();
    assert_eq!(d.corruption.nan_count, 1);
    assert_eq!(d.corruption.inf_count, 1);
    assert_eq!(d.rows.dead_neurons, 0);
    assert_eq!(d.columns.dead_mask, [false, false, true]);
    assert!(d.rows.near_stats.unwrap().rms_values[0].is_infinite());
    assert_eq!(d.rank.stable_rank, 1.0);
    assert_eq!(d.rank.rank_99, 1);
}

#[test]
fn exact_rank_of_diagonal_and_degenerate_matrices() {
    let bytes: Vec<u8> = [4.0f32, 0., 0., 0., 3., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    for shape in [[2, 3], [1, 6], [6, 1]] {
        let weight = Tensor::new(Dtype::F32, &shape, &bytes).unwrap();
        let matrix = Matrix::new(weight, None).unwrap();
        let rank = analyze(matrix, RankMode::Exact).unwrap().rank;
        assert_eq!(rank.valid, shape == [2, 3]);
        if rank.valid {
            assert_eq!(rank.top_sv, 4.0);
            assert_eq!(rank.stable_rank, 1.562);
            assert_eq!(rank.rank_99, 2);
        } else {
            assert_eq!(rank.stable_rank, 0.0);
        }
    }
}
