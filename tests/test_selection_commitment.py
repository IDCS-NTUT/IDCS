"""Selection timing contracts, independent of learned detection and wall clock."""
import math
from dataclasses import replace
from jetson.swarm_planner import SelectionCommitment,PlannerCandidateResult,PlannerDecision


def candidate(tid, damage=2., *, breakthrough=10., engage=1., feasible=True):
    return PlannerCandidateResult(target_id=tid,box_index=tid-1,expected_total_damage=damage,
        order=(tid,),breakthrough_time_s=breakthrough,time_to_engage_s=engage,
        damage_weight=2.,engageable_now=feasible,within_engage_distance=True)


def proposal(chosen,*rows):
    row=next(r for r in rows if r.target_id==chosen)
    return PlannerDecision(chosen_target_id=chosen,chosen_box_index=row.box_index,
        expected_total_damage=row.expected_total_damage,candidate_results=rows)


def apply(state,decision,previous,t):
    return state.apply(decision,previous_target_id=previous,now_s=t,min_dwell_s=.6,confirm_s=.15)


def test_noisy_proposals_cannot_interrupt_minimum_engagement_dwell():
    state=SelectionCommitment();a,b=candidate(1),candidate(2,0.)
    assert apply(state,proposal(1,a,b),None,0.).chosen_target_id==1
    for t in (.05,.10,.20,.35,.59):
        result=apply(state,proposal(2,b,a),1,t)
        assert result.chosen_target_id==1
        assert result.candidate_results[0].target_id==1  # picker rank is the committed order
    assert apply(state,proposal(2,b,a),1,.61).chosen_target_id==2


def test_challenger_must_persist_and_returning_to_current_cancels_it():
    state=SelectionCommitment();a,b=candidate(1),candidate(2,0.)
    apply(state,proposal(1,a,b),None,0.)
    assert apply(state,proposal(2,b,a),1,1.).chosen_target_id==1
    apply(state,proposal(1,a,b),1,1.1)
    assert apply(state,proposal(2,b,a),1,1.2).chosen_target_id==1
    assert apply(state,proposal(2,b,a),1,1.34).chosen_target_id==1
    assert apply(state,proposal(2,b,a),1,1.36).chosen_target_id==2


def test_feasibility_threshold_noise_is_not_an_immediate_escape():
    state=SelectionCommitment();a,b=candidate(1,2.,feasible=False),candidate(2,2.)
    apply(state,proposal(1,a,b),None,0.)
    assert apply(state,proposal(2,b,a),1,.1).chosen_target_id==1


def test_lost_or_out_of_range_target_releases_without_waiting():
    for missing in (True,False):
        state=SelectionCommitment();a,b=candidate(1),candidate(2)
        apply(state,proposal(1,a,b),None,0.)
        rows=(b,) if missing else (b,replace(a,within_engage_distance=False))
        assert apply(state,proposal(2,*rows),1,.05).chosen_target_id==2


def test_imminent_materially_larger_loss_can_interrupt_dwell():
    state=SelectionCommitment();a,b=candidate(1,2.,breakthrough=10.),candidate(2,0.,breakthrough=1.2)
    apply(state,proposal(1,a,b),None,0.)
    assert apply(state,proposal(2,b,a),1,.1).chosen_target_id==2
    # No urgency escape for tiny damage improvement, distant deadline or equal deadline.
    for new,old in ((replace(b,expected_total_damage=1.9),a),
                    (replace(b,breakthrough_time_s=8.),a),
                    (b,replace(a,breakthrough_time_s=1.2))):
        state=SelectionCommitment();apply(state,proposal(1,old,new),None,0.)
        assert apply(state,proposal(2,new,old),1,.1).chosen_target_id==1


def test_id_carry_over_preserves_dwell_and_source_reset_is_fresh():
    state=SelectionCommitment();a,b=candidate(1),candidate(2,0.)
    apply(state,proposal(1,a,b),None,0.)
    remapped=replace(a,target_id=3,box_index=2)
    assert apply(state,proposal(2,b,remapped),3,.1).chosen_target_id==3
    assert state.since_s==0.
    assert apply(SelectionCommitment(),proposal(2,b,remapped),None,.1).chosen_target_id==2


def test_rest_of_display_order_needs_a_persistent_reordering():
    state=SelectionCommitment();a,b,c=candidate(1),candidate(2),candidate(3)
    apply(state,proposal(1,a,b,c),None,0.)
    for t in (.1,.2):
        result=apply(state,proposal(1,a,c,b),1,t)
        assert [x.target_id for x in result.candidate_results]==[1,2,3]
    result=apply(state,proposal(1,a,c,b),1,.26)
    assert [x.target_id for x in result.candidate_results]==[1,3,2]


def test_coasting_tracks_cannot_challenge_or_add_fake_measurements():
    from tools.swarm_engagement_sim import build_runtime
    from jetson.swarm_planner import PlannerTrackObservation,PlannerFrameObservation
    runtime,_=build_runtime('rules','planner')
    a=PlannerTrackObservation(track_id=1,x=.45,y=.45,w=.05,h=.05,class_id='drone',
        confidence=.9,distance_m=6.,distance_src='width')
    b=replace(a,track_id=2,x=.55)
    first=PlannerFrameObservation(frame_id=1,width=1280,height=720,tracks=(a,b))
    runtime.update_and_select_observation(first,current_time_s=1.,previous_target_id=None)
    history=runtime._track_history[2]
    frame=replace(first,frame_id=2,tracks=(a,replace(b,missed_frames=4)))
    result=runtime.update_and_select_observation(frame,current_time_s=1.1,previous_target_id=1)
    assert result.decision.chosen_target_id==1
    assert {r.target_id for r in result.decision.candidate_results}=={1}
    assert runtime._track_history[2] is history
    assert next(a for a in result.assessments if a.track_id==2).engagement_rank is None
    runtime.reset_source_history()
    assert runtime._commitment.target_id is None


def test_sim_picker_rank_comes_only_from_the_actual_visual_catalog():
    from rpi.display.status import SystemStatus
    status=SystemStatus()
    catalog=dict(source='sim',session='source-A',policy='swarm_planner',selected_id=5,
        tracks=[dict(track_id=5,class_id='drone',confidence=.9,missed_frames=0)],
        assessments=[dict(track_id=5,engagement_rank=1)])
    status.on_agent(dict(target_catalog=dict(catalog=catalog,age_ms=0)),10.)
    assert status.target_rows(10.1)[0].rank==1
    catalog['policy']='sim_ground_truth'
    status.on_agent(dict(target_catalog=dict(catalog=catalog,age_ms=0)),10.2)
    assert status.target_rows(10.3)[0].rank is None
    assert not status.target_rows(11.)


def test_legal_track_zero_retains_history_like_other_native_ids():
    from tools.swarm_engagement_sim import build_runtime
    from jetson.swarm_planner import PlannerTrackObservation,PlannerFrameObservation
    runtime,_=build_runtime('rules','planner')
    a=PlannerTrackObservation(track_id=0,x=.45,y=.45,w=.05,h=.05,class_id='drone',
        confidence=.9,distance_m=6.,distance_src='width')
    frame=PlannerFrameObservation(frame_id=1,width=1280,height=720,tracks=(a,))
    runtime.update_and_select_observation(frame,current_time_s=1.,previous_target_id=None)
    history=runtime._track_history[0]
    runtime.update_and_select_observation(replace(frame,frame_id=2,tracks=(replace(a,missed_frames=1),)),
        current_time_s=1.1,previous_target_id=0)
    assert runtime._track_history[0] is history
    runtime.update_and_select_observation(replace(frame,frame_id=3,tracks=(replace(a,distance_m=5.),)),
        current_time_s=1.2,previous_target_id=0)
    assert runtime._track_history[0].last_seen_time_s==1.2
