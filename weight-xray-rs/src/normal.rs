//! Reproduce the fixed default_rng(0).standard_normal sketch used by
//! weight_xray.health. A different normal stream changes the reported
//! singular values even with the same oversampling and power iteration.
use nalgebra::DMatrix;

// PCG64 state and increment from default_rng(0).bit_generator.state.
struct Pcg64(u128);

impl Pcg64 {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(87136372517582989555478159403783844777);
        let mixed = (self.0 ^ (self.0 >> 64)) as u64;
        mixed.rotate_right((self.0 >> 122) as u32)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

// 256 equal-area Ziggurat strips for the unnormalized normal density.
// Strip zero includes the tail beyond R. Derive boundaries once per sketch.
const R: f64 = 3.654152885361009;
const AREA: f64 = 0.004928673233974658;

struct Normal {
    rng: Pcg64,
    width: [f64; 256],
    density: [f64; 256],
}

impl Normal {
    fn new() -> Self {
        let mut width = [0.0; 256];
        let mut density = [0.0; 256];
        density[0] = 1.0;
        width[255] = R;
        density[255] = (-0.5 * R * R).exp();
        width[0] = AREA / density[255];
        for i in (1..255).rev() {
            density[i] = density[i + 1] + AREA / width[i + 1];
            width[i] = (-2.0 * density[i].ln()).sqrt();
        }
        Self {
            rng: Pcg64(35399562948360463058890781895381311971),
            width,
            density,
        }
    }

    fn next(&mut self) -> f64 {
        loop {
            let bits = self.rng.next();
            let i = (bits & 255) as usize;
            let mag = (bits >> 9) & ((1 << 52) - 1);
            let x = self.width[i] * (mag as f64 / (1_u64 << 52) as f64);
            let signed = if bits & 256 == 0 { x } else { -x };
            if i == 0 {
                if x < R {
                    return signed;
                }
                loop {
                    let excess = -(-self.rng.unit()).ln_1p() / R;
                    if -2.0 * (-self.rng.unit()).ln_1p() > excess * excess {
                        let tail = R + excess;
                        return if mag & 256 == 0 { tail } else { -tail };
                    }
                }
            }
            if (i > 1 && x < self.width[i - 1])
                || self.density[i] + self.rng.unit() * (self.density[i - 1] - self.density[i])
                    < (-0.5 * x * x).exp()
            {
                return signed;
            }
        }
    }
}

pub(super) fn sketch(rows: usize, cols: usize) -> DMatrix<f64> {
    let mut normal = Normal::new();
    DMatrix::from_row_iterator(rows, cols, (0..rows * cols).map(|_| normal.next()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_seed_zero_including_rejection_draws() {
        let omega = sketch(512, 272);
        for (i, expected) in [
            (0, 0.1257302210933933),
            (1, -0.1321048632913019),
            (100, 0.5026828498748657),
            (999, -0.22997115548100328),
            (3123, 1.5149803705019858),
            (40000, 0.17576264654184956),
            (88888, -2.2327748094594297),
            (139263, -0.22279632546441286),
        ] {
            let actual = omega[(i / 272, i % 272)];
            assert!((actual - expected).abs() < 1e-12, "{i}: {actual}");
        }
    }
}
