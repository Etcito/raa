//! CPU tests of the impostor bake cache, reference counting and automatic LOD groups.

use std::collections::{BTreeMap, BTreeSet};

use raa_impostor::groups::{
    Acquire, AssetIdentity, AssetStore, ImpostorGroupConfig, ImpostorGroupRegistry, ImpostorLevel,
    projected_pixels, select_level,
};
use raa_math::{Mat4, Vec3};

fn identity(key: &str) -> AssetIdentity {
    AssetIdentity {
        key: key.into(),
        grid: 8,
        resolution: 128,
        material: None,
        budget_bytes: 8 << 20,
        persist: false,
    }
}

#[test]
fn repeated_placements_share_one_bake_and_free_with_the_last_reference() {
    let mut store: AssetStore<&str> = AssetStore::default();
    let Acquire::Start(token) = store.acquire(&identity("tree")) else {
        panic!("the first request bakes");
    };
    store.set_promise(token, "promise");
    assert_eq!(store.acquire(&identity("tree")), Acquire::Join("promise"));
    assert!(!store.is_ready(7), "pending assets are never selectable");
    assert!(matches!(
        store.acquire(&identity("rock")),
        Acquire::Start(_)
    ));
    assert!(store.complete(token, 7, None));
    assert_eq!(store.acquire(&identity("tree")), Acquire::Ready(7));
    // Three references: two pending waiters and one later request.
    assert!(!store.release(7).unwrap());
    assert!(!store.release(7).unwrap());
    assert!(store.release(7).unwrap());
    assert_eq!(store.release(7).unwrap_err().code(), "impostor.invalid");
    assert!(matches!(
        store.acquire(&identity("tree")),
        Acquire::Start(_)
    ));
}

#[test]
fn failed_or_invalidated_bakes_publish_nothing() {
    let mut store: AssetStore<u32> = AssetStore::default();
    let Acquire::Start(token) = store.acquire(&identity("tree")) else {
        panic!();
    };
    store.set_promise(token, 1);
    store.fail(token);
    assert!(!store.complete(token, 3, None), "the caller frees asset 3");
    let Acquire::Start(token) = store.acquire(&identity("tree")) else {
        panic!("a failed bake can be retried");
    };
    store.invalidate();
    assert!(!store.complete(token, 4, None));
    assert_eq!(store.pending_count(), 0);
    let Acquire::Start(token) = store.acquire(&identity("kept")) else {
        panic!();
    };
    assert!(store.complete(token, 5, Some(vec![1, 2])));
    assert_eq!(store.data(5).unwrap(), [1, 2]);
    let Acquire::Start(token) = store.acquire(&identity("dropped")) else {
        panic!();
    };
    assert!(store.complete(token, 6, None));
    assert_eq!(store.data(6).unwrap_err().code(), "impostor.invalid");
}

fn config(full: &[u32]) -> ImpostorGroupConfig {
    ImpostorGroupConfig {
        root: 1,
        full: full.to_vec(),
        atlas: 9,
        switch_pixels: 100.0,
        hysteresis_pixels: 20.0,
        level: ImpostorLevel::Auto,
        cast_shadow: true,
    }
}

fn set(
    registry: &mut ImpostorGroupRegistry,
    id: &str,
    config: Option<ImpostorGroupConfig>,
    live: &BTreeMap<u32, bool>,
    foreign: &[u32],
) -> Result<Vec<(u32, bool)>, raa_impostor::Error> {
    registry.set(
        id,
        config,
        |root| root == 1,
        |h| live.get(&h).copied(),
        |atlas| atlas == 9,
        &foreign.iter().copied().collect::<BTreeSet<_>>(),
    )
}

#[test]
fn group_refusals_change_nothing_and_removal_restores_caller_visibility() {
    let live: BTreeMap<u32, bool> = [(10, true), (11, false), (12, true)].into();
    let mut registry = ImpostorGroupRegistry::default();
    set(&mut registry, "a", Some(config(&[10, 11])), &live, &[]).unwrap();
    let bad = [
        ImpostorGroupConfig {
            root: 2,
            ..config(&[12])
        },
        ImpostorGroupConfig {
            atlas: 8,
            ..config(&[12])
        },
        ImpostorGroupConfig {
            switch_pixels: 0.0,
            ..config(&[12])
        },
        ImpostorGroupConfig {
            hysteresis_pixels: -1.0,
            ..config(&[12])
        },
        ImpostorGroupConfig {
            switch_pixels: f32::NAN,
            ..config(&[12])
        },
        config(&[]),
        config(&[12, 12]),
        config(&[13]),
        config(&[10]),
    ];
    for c in bad {
        assert!(set(&mut registry, "b", Some(c), &live, &[]).is_err());
    }
    assert!(set(&mut registry, "b", Some(config(&[12])), &live, &[12]).is_err());
    assert_eq!(registry.groups.len(), 1);
    assert!(registry.claims(10) && !registry.claims(12));
    // The override hid instance 10; a replacement keeps the saved caller visibility.
    let hidden: BTreeMap<u32, bool> = [(10, false), (11, false)].into();
    set(&mut registry, "a", Some(config(&[10, 11])), &hidden, &[]).unwrap();
    assert_eq!(
        set(&mut registry, "a", None, &hidden, &[]).unwrap(),
        [(10, true), (11, false)]
    );
    assert!(registry.groups.is_empty());
}

#[test]
fn switching_has_hysteresis_per_view_and_release_detaches_to_full() {
    let sequence = [150.0, 101.0, 99.0, 110.0, 119.9, 120.1, 105.0, 99.9];
    let mut level = 0;
    let levels: Vec<u8> = sequence
        .iter()
        .map(|&px| {
            level = select_level(level, px, 100.0, 20.0);
            level
        })
        .collect();
    assert_eq!(levels, [0, 0, 1, 1, 1, 0, 0, 1]);

    let live: BTreeMap<u32, bool> = [(10, true)].into();
    let mut registry = ImpostorGroupRegistry::default();
    set(&mut registry, "a", Some(config(&[10])), &live, &[]).unwrap();
    let record = registry.groups.get_mut("a").unwrap();
    assert!(!record.status.ready);
    assert_eq!(record.select(0, 50.0, false), 1);
    assert_eq!(record.select(1, 110.0, false), 0, "views are independent");
    assert_eq!(record.select(0, 110.0, false), 1);
    assert_eq!(record.select(0, 50.0, true), 0, "camera at the sphere");
    record.config.level = ImpostorLevel::Impostor;
    assert_eq!(record.select(0, 500.0, true), 1, "forced");
    assert!(!record.track_world(0, Mat4::IDENTITY));
    assert!(!record.track_world(0, Mat4::IDENTITY), "still");
    let moved = Mat4::from_trs(Vec3::X, raa_math::Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0));
    assert!(record.track_world(0, moved));
    assert!(
        !record.track_world(1, moved),
        "each view has its own history"
    );
    assert_eq!(registry.detach_atlas(9), [(10, true)]);
    let status = &registry.groups["a"].status;
    assert_eq!((status.level, status.ready), (0, false));
    assert!(status.error.is_some());
}

#[test]
fn projected_size_follows_distance_not_camera_rotation() {
    let (px, inside) = projected_pixels(
        Vec3::new(0.0, 0.0, -10.0),
        1.0,
        Vec3::ZERO,
        std::f32::consts::FRAC_PI_2,
        None,
        1000,
    );
    assert!((px - 100.0).abs() < 1e-3 && !inside);
    let (beside, _) = projected_pixels(
        Vec3::new(10.0, 0.0, 0.0),
        1.0,
        Vec3::ZERO,
        std::f32::consts::FRAC_PI_2,
        None,
        1000,
    );
    assert!((beside - px).abs() < 1e-3);
    assert!(projected_pixels(Vec3::ZERO, 1.0, Vec3::X, 1.0, None, 1000).1);
    let (ortho, _) = projected_pixels(Vec3::ZERO, 1.0, Vec3::X, 1.0, Some(20.0), 1000);
    assert!((ortho - 100.0).abs() < 1e-3);
}
