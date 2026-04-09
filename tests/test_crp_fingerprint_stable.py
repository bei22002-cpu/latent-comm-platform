from latent_comm_platform.protocol import CRPAtom, CRPPacket, CRPOp, Intent, StateDiff


def test_fingerprint_stable_is_order_independent() -> None:
    d = StateDiff(added={"k": 1}, updated={"u": {"a": 1}}, removed=["x"])
    a = CRPPacket(
        atoms=[
            CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}, w=1.0),
            CRPAtom(op=CRPOp.TARGET, args={"v": "API"}, w=0.9),
        ]
    )
    b = CRPPacket(
        atoms=[
            CRPAtom(op=CRPOp.TARGET, args={"v": "API"}, w=0.9),
            CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}, w=1.0),
        ]
    )
    fa = a.fingerprint_stable(intent=Intent.plan, task_id="t1", state_diff=d)
    fb = b.fingerprint_stable(intent=Intent.plan, task_id="t1", state_diff=d)
    assert fa == fb
    assert len(fa) == 64


def test_intent_and_task_change_fingerprint() -> None:
    p = CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={}, w=1.0)])
    x = p.fingerprint_stable(intent=Intent.plan, task_id="t", state_diff=None)
    y = p.fingerprint_stable(intent=Intent.execute, task_id="t", state_diff=None)
    z = p.fingerprint_stable(intent=Intent.plan, task_id="u", state_diff=None)
    assert x != y
    assert x != z
