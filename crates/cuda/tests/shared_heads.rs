use rlf_cuda::{DeviceBuffer, Gpu, ops};

const GUARD: u32 = 0xdeadbeef;

fn guarded(gpu: &std::sync::Arc<Gpu>, count: usize) -> DeviceBuffer<u32> {
    DeviceBuffer::from_slice(gpu, &vec![GUARD; count + 2])
}

fn assert_guarded(buffer: &DeviceBuffer<u32>, expected: &[u32]) {
    let actual = buffer.to_vec();
    assert_eq!(actual.len(), expected.len() + 2);
    assert_eq!(actual[0], GUARD, "leading guard changed");
    assert_eq!(actual[actual.len() - 1], GUARD, "trailing guard changed");
    assert_eq!(&actual[1..actual.len() - 1], expected);
}

#[test]
fn split_preserves_bits_omitted_outputs_and_boundaries() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    // Includes signed zeros, infinities, subnormals and quiet/signaling NaN payloads.
    let bits = [0, 0x80000000, 0x7f800000, 0xff800000, 1, 0x80000001, 0x7fc12345, 0x7f812345, 0xffc54321, 0x3f800000];
    for (rows, actions) in [(0, 7), (1, 0), (257, 0), (1, 1), (257, 1), (263, 17), (1031, 90)] {
        let joint: Vec<u32> = (0..rows * (actions + 1)).map(|i| bits[i % bits.len()]).collect();
        let mut padded = vec![GUARD];
        padded.extend_from_slice(&joint);
        padded.push(GUARD);
        let source = DeviceBuffer::from_slice(&gpu, &padded);
        let expected_logits: Vec<_> = (0..rows).flat_map(|r| joint[r * (actions + 1)..r * (actions + 1) + actions].iter().copied()).collect();
        let expected_values: Vec<_> = (0..rows).map(|r| joint[r * (actions + 1) + actions]).collect();
        for (actor, critic) in [(true, true), (true, false), (false, true), (false, false)] {
            let logits = guarded(&gpu, rows * actions);
            let values = guarded(&gpu, rows);
            ops::split_actor_value(&gpu, rows, actions, source.at(1), if actor { logits.at(1) } else { 0 }, if critic { values.at(1) } else { 0 });
            assert_guarded(&logits, &if actor { expected_logits.clone() } else { vec![GUARD; rows * actions] });
            assert_guarded(&values, &if critic { expected_values.clone() } else { vec![GUARD; rows] });
        }
        assert_eq!(source.to_vec(), padded, "split changed its source");
    }
    // Empty operations do not dereference any pointer or require an allocation.
    ops::split_actor_value(&gpu, 0, 17, 0, 0, 0);
    ops::split_actor_value(&gpu, 17, 0, 0, 0, 0);
}

#[test]
fn pack_weights_only_value_head_once_and_preserves_actor_bits() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let bits = [0, 0x80000000, 0x7f800000, 0xff800000, 1, 0x80000001, 0x7fc12345, 0x7f812345, 0x3f800000];
    for (rows, actions) in [(0, 7), (1, 0), (257, 0), (1, 1), (257, 1), (263, 17), (1031, 90)] {
        let actor: Vec<u32> = (0..rows * actions).map(|i| bits[i % bits.len()]).collect();
        let values: Vec<f32> = (0..rows).map(|r| if r == 0 { -0.0 } else { (r as f32 - 100.0) * 0.017 }).collect();
        let mut actor_padded = vec![GUARD];
        actor_padded.extend_from_slice(&actor);
        actor_padded.push(GUARD);
        let mut value_padded = vec![GUARD];
        value_padded.extend(values.iter().map(|v| v.to_bits()));
        value_padded.push(GUARD);
        let d_actor = DeviceBuffer::from_slice(&gpu, &actor_padded);
        let d_values = DeviceBuffer::from_slice(&gpu, &value_padded);
        for coefficient in [0.0f32, 1.0, 0.3, -2.5] {
            for (has_actor, has_value) in [(true, true), (true, false), (false, true), (false, false)] {
                let out = guarded(&gpu, rows * (actions + 1));
                ops::pack_actor_value_grads(&gpu, rows, actions, if has_actor { d_actor.at(1) } else { 0 }, if has_value { d_values.at(1) } else { 0 }, coefficient, out.at(1));
                let mut expected = Vec::with_capacity(rows * (actions + 1));
                for r in 0..rows {
                    for c in 0..actions {
                        expected.push(if has_actor { actor[r * actions + c] } else { 0 });
                    }
                    expected.push(if has_value { (coefficient * values[r]).to_bits() } else { 0 });
                }
                assert_guarded(&out, &expected);
            }
        }
        assert_eq!(d_actor.to_vec(), actor_padded, "pack changed actor gradients");
        assert_eq!(d_values.to_vec(), value_padded, "pack changed value gradients");
    }
    ops::pack_actor_value_grads(&gpu, 0, 17, 0, 0, 0.5, 0);
}

#[test]
fn checked_pack_rejects_each_invalid_loss_stat_without_extra_output_writes() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let (rows, actions) = (263, 3);
    let actor: Vec<f32> = (0..rows * actions).map(|i| (i as f32 - 100.0) * 0.003).collect();
    let values: Vec<f32> = (0..rows).map(|r| r as f32 * -0.017).collect();
    let d_actor = DeviceBuffer::from_slice(&gpu, &actor);
    let d_values = DeviceBuffer::from_slice(&gpu, &values);
    let mut stats = [0.0f32; ops::POLICY_STATS + ops::VALUE_STATS];
    let mut d_stats = DeviceBuffer::from_slice(&gpu, &stats);
    let expected: Vec<_> = (0..rows).flat_map(|r| {
        actor[r * actions..(r + 1) * actions].iter().map(|x| x.to_bits())
            .chain(std::iter::once((0.3 * values[r]).to_bits()))
    }).collect();
    for (policy, value) in [(true, true), (true, false), (false, true)] {
        let out = guarded(&gpu, rows * (actions + 1));
        ops::pack_actor_value_grads_checked(&gpu, rows, actions, d_actor.ptr(), d_values.ptr(), 0.3,
            if policy { d_stats.ptr() } else { 0 }, if value { d_stats.at(ops::POLICY_STATS) } else { 0 }, out.at(1));
        assert_guarded(&out, &expected);
    }
    for i in 0..stats.len() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            stats[i] = bad;
            d_stats.upload(&stats);
            let out = guarded(&gpu, rows * (actions + 1));
            ops::pack_actor_value_grads_checked(&gpu, rows, actions, d_actor.ptr(), d_values.ptr(), 0.3,
                d_stats.ptr(), d_stats.at(ops::POLICY_STATS), out.at(1));
            assert_guarded(&out, &vec![0x7fc00000; rows * (actions + 1)]);
            // Omitting the invalid head's stats retains the ordinary bit-exact packing behavior.
            ops::pack_actor_value_grads_checked(&gpu, rows, actions, d_actor.ptr(), d_values.ptr(), 0.3,
                if i < ops::POLICY_STATS { 0 } else { d_stats.ptr() },
                if i < ops::POLICY_STATS { d_stats.at(ops::POLICY_STATS) } else { 0 }, out.at(1));
            assert_guarded(&out, &expected);
            stats[i] = 0.0;
        }
    }
    ops::pack_actor_value_grads_checked(&gpu, 0, 17, 0, 0, 0.5, 0, 0, 0);
}
