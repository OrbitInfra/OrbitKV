use super::*;

pub(in crate::peer) fn with_epoch(
    segments: &PeerSegments,
    peer: &PeerIdentity,
    epoch: &str,
) -> Arc<PeerIdentity> {
    segments
        .get(peer.identity.member.clone(), &peer.identity.endpoint, epoch)
        .unwrap()
}

pub(in crate::peer) fn fence(segments: &PeerSegments) {
    segments.membership.fence();
}

#[tokio::test]
async fn warm_open_reuses_cached_peer_segment() {
    use orbitkv_state::CacheOwner;
    let owner = CacheOwner {
        endpoint: "local".into(),
        incarnation: uuid::Uuid::new_v4(),
    };
    let remote = CacheOwner {
        endpoint: "remote".into(),
        incarnation: uuid::Uuid::new_v4(),
    };
    let view = Arc::new(MembershipView::new(owner.clone()));
    assert!(view.renew(Instant::now(), Duration::from_secs(60)));
    view.replace_members([
        ("local".into(), 1, owner),
        ("remote".into(), 1, remote.clone()),
    ]);
    let control = Arc::new(crate::peer::restore::tests::Control::default());
    let segments = PeerSegments::new(control.engine(), Arc::clone(&view));
    let id = segments
        .get(view.lease(&remote).unwrap(), "control", "epoch")
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let first = id.open(deadline).unwrap();
    let second = id.open(deadline).unwrap();
    assert!(Arc::ptr_eq(&first.peer, &second.peer));
    drop((first, second));
}
