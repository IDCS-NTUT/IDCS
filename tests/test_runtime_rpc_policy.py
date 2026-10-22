from common.runtime_rpc import owner_rpc_timeout


def test_only_non_actuating_native_source_commit_has_cold_handover_budget():
    assert owner_rpc_timeout('perception','commit')==1.5
    for role in ['perception','controller','bridge','renderer']:
        for phase in ['prepare','status','stop','permit','abort','commit']:
            if (role,phase)!=('perception','commit'):
                assert owner_rpc_timeout(role,phase)==.5
