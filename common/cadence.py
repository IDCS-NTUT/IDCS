"""Fixed-phase monotonic scheduling; skip missed periods, never catch up in bursts."""


def advance_deadline(deadline_ns,finished_ns,period_ns):
    if (any(type(value) is not int for value in (deadline_ns,finished_ns,period_ns))
            or deadline_ns<0 or finished_ns<deadline_ns or period_ns<=0):
        raise ValueError('valid due monotonic deadline and positive period required')
    return deadline_ns+((finished_ns-deadline_ns)//period_ns+1)*period_ns
