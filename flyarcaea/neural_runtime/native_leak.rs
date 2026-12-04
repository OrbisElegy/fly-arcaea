use std::slice;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn flyarcaea_leak(
    n: usize,
    voltage: *mut f32,
    conductance: *mut f32,
    membrane_decay: f32,
    conductance_decay: f32,
    gain: f32,
    threshold: f32,
) -> u8 {
    let voltage = unsafe { slice::from_raw_parts_mut(voltage, n) };
    let conductance = unsafe { slice::from_raw_parts_mut(conductance, n) };
    let mut spikes = false;
    for (voltage, conductance) in voltage.iter_mut().zip(conductance) {
        let drive = *conductance * gain;
        *voltage = *voltage * membrane_decay + drive;
        *conductance *= conductance_decay;
        spikes |= *voltage > threshold;
    }
    u8::from(spikes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn flyarcaea_leak_quiet(
    n: usize,
    voltage: *mut f32,
    conductance: *mut f32,
    membrane_decay: f32,
    conductance_decay: f32,
    gain: f32,
    threshold: f32,
) -> u8 {
    // Each tested value is below the half-ULP boundary for an unchanged decay,
    // and its (conductance) drive rounds to signed zero.
    if !(24.0 * (1.0 - f64::from(conductance_decay)) < 0.5
        && 96.0 * (1.0 - f64::from(membrane_decay)) < 0.5
        && conductance_decay > 0.0 && conductance_decay <= 1.0
        && membrane_decay > 0.0 && membrane_decay <= 1.0
        && 24.0 * f64::from(gain).abs() < 0.5 && threshold >= f32::MIN_POSITIVE) {
        return unsafe {
            flyarcaea_leak(n, voltage, conductance, membrane_decay, conductance_decay, gain, threshold)
        };
    }
    let mut has_spikes = _mm256_setzero_ps();
    let vd = _mm256_set1_ps(membrane_decay);
    let cd = _mm256_set1_ps(conductance_decay);
    let g = _mm256_set1_ps(gain);
    let t = _mm256_set1_ps(threshold);
    let abs_mask = _mm256_set1_epi32(i32::MAX);
    let v_quiet = _mm256_set1_epi32(96);
    let c_quiet = _mm256_set1_epi32(24);
    let neg_zero = _mm256_set1_epi32(i32::MIN);
    let last = n - n % 8;
    for i in (0..last).step_by(8) {
        unsafe {
            let v = _mm256_loadu_ps(voltage.add(i));
            let c = _mm256_loadu_ps(conductance.add(i));
            let vb = _mm256_castps_si256(v);
            let cb = _mm256_castps_si256(c);
            let live = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_and_si256(vb, abs_mask), v_quiet),
                                _mm256_cmpgt_epi32(_mm256_and_si256(cb, abs_mask), c_quiet)),
                _mm256_cmpeq_epi32(vb, neg_zero),
            );
            if _mm256_testz_si256(live, live) != 0 {
                continue;
            }
            let updated = _mm256_add_ps(_mm256_mul_ps(v, vd), _mm256_mul_ps(c, g));
            _mm256_storeu_ps(voltage.add(i), updated);
            _mm256_storeu_ps(conductance.add(i), _mm256_mul_ps(c, cd));
            has_spikes = _mm256_or_ps(has_spikes, _mm256_cmp_ps::<_CMP_GT_OQ>(updated, t));
        }
    }
    let tail = unsafe {
        flyarcaea_leak(n-last, voltage.add(last), conductance.add(last),
                       membrane_decay, conductance_decay, gain, threshold)
    };
    u8::from(tail != 0 || _mm256_movemask_ps(has_spikes) != 0)
}

/// The caller owns two non-overlapping writable arrays of n float32 elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flyarcaea_leak_v1(
    n: usize, voltage: *mut f32, conductance: *mut f32,
    membrane_decay: f32, conductance_decay: f32, gain: f32, threshold: f32,
) -> u8 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { flyarcaea_leak_quiet(n, voltage, conductance, membrane_decay,
                                             conductance_decay, gain, threshold) };
    }
    unsafe { flyarcaea_leak(n, voltage, conductance, membrane_decay,
                            conductance_decay, gain, threshold) }
}
