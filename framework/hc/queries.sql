-- Copyright 2026 Google LLC
--
-- Licensed under the Apache License, Version 2.0 (the "License");
-- you may not use this file except in compliance with the License.
-- You may obtain a copy of the License at
--
--     http://www.apache.org/licenses/LICENSE-2.0
--
-- Unless required by applicable law or agreed to in writing, software
-- distributed under the License is distributed on an "AS IS" BASIS,
-- WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
-- See the License for the specific language governing permissions and
-- limitations under the License.

-- Named SQL queries for Hillclimber coordination operations.
-- Every parameter uses SQLite `:name` syntax; positional `?` bindings are forbidden.

-- name: has_user_tables
SELECT 1
FROM sqlite_master
WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
LIMIT 1;

-- name: list_dispatched_jobs
SELECT j.*
FROM Jobs j
JOIN Candidates c ON c.id = j.candidate
WHERE c.campaign_id = :campaign_id AND j.status = :status
ORDER BY j.rowid ASC;

-- name: update_job_status
UPDATE Jobs
SET status = :status
WHERE job_id = :job_id AND status = 'Dispatched';

-- name: insert_protocol
INSERT INTO Protocols (
    workload_kind, primary_metric, compute_profile, primary_metric_unit,
    primary_metric_direction, primary_metric_statistic, min_replicates,
    min_win_percentage, max_cell_regression_percentage, noise_floor_percentage,
    max_rounds, max_barren_rounds, target_improvement_percent,
    has_accuracy_gate, accuracy_gate_metric, accuracy_gate_comparator,
    accuracy_gate_threshold, accuracy_gate_is_relative, accuracy_gate_relative_to,
    exec_image, exec_microbenchmark_target, exec_base_server_args,
    exec_base_client_args, exec_base_eval_args, exec_eval_recipe_args
) VALUES (
    :workload_kind, :primary_metric, :compute_profile, :primary_metric_unit,
    :primary_metric_direction, :primary_metric_statistic, :min_replicates,
    :min_win_percentage, :max_cell_regression_percentage, :noise_floor_percentage,
    :max_rounds, :max_barren_rounds, :target_improvement_percent,
    :has_accuracy_gate, :accuracy_gate_metric, :accuracy_gate_comparator,
    :accuracy_gate_threshold, :accuracy_gate_is_relative, :accuracy_gate_relative_to,
    :exec_image, :exec_microbenchmark_target, :exec_base_server_args,
    :exec_base_client_args, :exec_base_eval_args, :exec_eval_recipe_args
);

-- name: insert_protocol_cell
INSERT INTO Protocol_Cells (
    protocol_id, cell_index, topology, weight, prefill, decode,
    concurrency, sequence_length, global_batch_size, per_device_batch_size
) VALUES (
    :protocol_id, :cell_index, :topology, :weight, :prefill, :decode,
    :concurrency, :sequence_length, :global_batch_size, :per_device_batch_size
);

-- name: update_protocol_microbenchmark_target
UPDATE Protocols
SET exec_microbenchmark_target = :target
WHERE id = :id;

-- name: get_campaign_by_id
SELECT *
FROM Campaigns
WHERE id = :id;

-- name: insert_campaign
INSERT INTO Campaigns (
    name, owner, target_model, engine, accelerator, created_at, closed_at,
    protocol, microbenchmark_protocol, champion, initial_version,
    entry_baseline, current_baseline, close_reason,
    num_consecutive_barren_rounds, state, block_reason
) VALUES (
    :name, :owner, :target_model, :engine, :accelerator, :created_at, NULL,
    :protocol, :microbenchmark_protocol, NULL, 0, NULL, NULL, NULL, 0,
    :state, NULL
);

-- name: set_campaign_initial_version
UPDATE Campaigns
SET initial_version = :initial_version
WHERE id = :id;

-- name: count_campaign_jobs_by_kind
SELECT COUNT(*) AS cnt
FROM Jobs j
JOIN Candidates c ON c.id = j.candidate
WHERE c.campaign_id = :campaign_id AND j.kind = :kind;

-- name: set_campaign_microbenchmark_protocol
UPDATE Campaigns
SET microbenchmark_protocol = :protocol_id
WHERE id = :id;

-- name: update_campaign_block_state
UPDATE Campaigns
SET state = :state, block_reason = :block_reason
WHERE id = :id;

-- name: close_campaign
UPDATE Campaigns
SET state = :state, close_reason = :close_reason, closed_at = :closed_at, block_reason = NULL
WHERE id = :id AND state != 'Closed';

-- name: get_open_round
SELECT *
FROM Rounds
WHERE campaign = :campaign_id AND state = :state;

-- name: get_max_round_number
SELECT COALESCE(MAX(round_number), 0) AS max_num
FROM Rounds
WHERE campaign = :campaign_id;

-- name: insert_round
INSERT INTO Rounds (campaign, round_number, current_champion, state)
VALUES (:campaign_id, :round_number, :current_champion, :state);

-- name: get_campaign_hypothesis
SELECT h.*
FROM Hypotheses h
JOIN Rounds r ON r.id = h.round_created
WHERE h.id = :hypothesis_id AND r.campaign = :campaign_id;

-- name: insert_hypothesis
INSERT INTO Hypotheses (
    round_created, lever_kind, target_scope, short_claim, state, claim, refutation_reason
) VALUES (
    :round_created, :lever_kind, :target_scope, :short_claim, :state, :claim, NULL
);

-- name: insert_hypothesis_canonical_op
INSERT INTO Hypothesis_Canonical_Ops (hypothesis_id, op_index, layer_kind, operator)
VALUES (:hypothesis_id, :op_index, :layer_kind, :operator);

-- name: insert_hypothesis_relayout_edge
INSERT INTO Hypothesis_Relayout_Edges (
    hypothesis_id, edge_index, producer_layer_kind, producer_operator,
    consumer_layer_kind, consumer_operator
) VALUES (
    :hypothesis_id, :edge_index, :producer_layer_kind, :producer_operator,
    :consumer_layer_kind, :consumer_operator
);

-- name: insert_hypothesis_evidence
INSERT INTO Hypothesis_Evidence (
    hypothesis_id, evidence_index, source_type, locator, summary
) VALUES (
    :hypothesis_id, :evidence_index, :source_type, :locator, :summary
);

-- name: insert_hypothesis_code_ref
INSERT INTO Hypothesis_Code_Refs (hypothesis_id, ref_index, code_ref)
VALUES (:hypothesis_id, :ref_index, :code_ref);

-- name: refute_hypothesis
UPDATE Hypotheses
SET state = :state, refutation_reason = :reason
WHERE id = :id;

-- name: get_campaign_candidate
SELECT *
FROM Candidates
WHERE id = :id AND campaign_id = :campaign_id;

-- name: insert_candidate
INSERT INTO Candidates (
    campaign_id, round, sha, tree_sha, patch_sha,
    short_innovation, superseded_by, innovation, abandoned_reason
) VALUES (
    :campaign_id, :round, :sha, :tree_sha, :patch_sha,
    :short_innovation, NULL, :innovation, NULL
);

-- name: insert_candidate_parent
INSERT INTO Candidate_Parents (candidate_id, parent_index, parent_id)
VALUES (:candidate_id, :parent_index, :parent_id);

-- name: insert_hypothesis_candidate
INSERT INTO Hypothesis_Candidates (hypothesis_id, candidate_id)
VALUES (:hypothesis_id, :candidate_id);

-- name: set_candidate_superseded_by
UPDATE Candidates
SET superseded_by = :superseded_by
WHERE id = :id;

-- name: abandon_candidate
UPDATE Candidates
SET abandoned_reason = :reason
WHERE id = :id;

-- name: insert_review
INSERT INTO Reviews (
    candidate, hypothesis, human_authored, reviewer, approval,
    short_comments, conditions, comments
) VALUES (
    :candidate, :hypothesis, :human_authored, :reviewer, :approval,
    :short_comments, :conditions, :comments
);

-- name: insert_measurement
INSERT INTO Measurements (
    trial, subject, protocol, env_image, env_image_digest,
    env_python_version, env_jax_version, env_jaxlib_version,
    env_torch_version, env_torch_tpu_version, env_engine_version,
    env_libtpu_init_args, env_xla_flags
) VALUES (
    :trial, :subject, :protocol, :env_image, :env_image_digest,
    :env_python_version, :env_jax_version, :env_jaxlib_version,
    :env_torch_version, :env_torch_tpu_version, :env_engine_version,
    :env_libtpu_init_args, :env_xla_flags
);

-- name: insert_measurement_metric
INSERT INTO Measurement_Metrics (
    measurement_id, cell_id, metric_name, value, n, stdev, min_val, max_val
) VALUES (
    :measurement_id, :cell_id, :metric_name, :value, :n, :stdev, :min_val, :max_val
);

-- name: insert_measurement_artifact
INSERT INTO Measurement_Artifacts (measurement_id, artifact_index, artifact_path)
VALUES (:measurement_id, :artifact_index, :artifact_path);

-- name: insert_measurement_job
INSERT INTO Measurement_Jobs (measurement_id, job_index, job_id)
VALUES (:measurement_id, :job_index, :job_id);

-- name: set_job_measurement
UPDATE Jobs
SET measurement = :measurement_id
WHERE job_id = :job_id;

-- name: get_measurement_primary_metrics
SELECT cell_id, value, n
FROM Measurement_Metrics
WHERE measurement_id = :measurement_id AND metric_name = :metric_name;

-- name: get_existing_decision
SELECT id, verdict, reason
FROM Decisions
WHERE is_e2e = :is_e2e
  AND subject_measurement = :subject_measurement
  AND reference_measurement = :reference_measurement
ORDER BY id DESC
LIMIT 1;

-- name: insert_decision
INSERT INTO Decisions (
    round, is_e2e, subject_measurement, reference_measurement, verdict, reason
) VALUES (
    :round, :is_e2e, :subject_measurement, :reference_measurement, :verdict, :reason
);

-- name: get_campaign_measurement
SELECT m.*
FROM Measurements m
JOIN Candidates c ON c.id = m.subject
WHERE m.id = :measurement_id AND c.campaign_id = :campaign_id;

-- name: get_measurement_by_id
SELECT *
FROM Measurements
WHERE id = :id;

-- name: list_candidate_decisions
SELECT d.*,
       sm.trial AS subj_trial,
       rm.subject AS ref_subject,
       rm.protocol AS ref_protocol,
       rm.trial AS ref_trial
FROM Decisions d
JOIN Measurements sm ON sm.id = d.subject_measurement
JOIN Measurements rm ON rm.id = d.reference_measurement
WHERE sm.subject = :candidate_id
ORDER BY d.id DESC;

-- name: get_latest_settled_accuracy
SELECT passed_accuracy
FROM Jobs
WHERE candidate = :candidate_id
  AND kind = :kind
  AND status = :status
  AND passed_accuracy IS NOT NULL
ORDER BY rowid DESC
LIMIT 1;

-- name: has_dispatched_e2e_or_accuracy_job
SELECT 1
FROM Jobs
WHERE candidate = :candidate_id
  AND kind IN (:e2e_kind, :accuracy_kind)
  AND status = :status
LIMIT 1;

-- name: has_paired_champion_e2e_in_flight
SELECT 1
FROM Jobs cj
JOIN Jobs bj ON bj.trial = cj.trial AND bj.protocol = cj.protocol
WHERE cj.candidate = :candidate_id
  AND cj.kind = :e2e_kind
  AND cj.status = :succeeded_status
  AND cj.trial IS NOT NULL
  AND bj.candidate = :champion_candidate_id
  AND bj.kind = :e2e_kind
  AND bj.status = :dispatched_status
LIMIT 1;

-- name: has_dispatched_job_by_kind
SELECT 1
FROM Jobs
WHERE candidate = :candidate_id AND kind = :kind AND status = :status
LIMIT 1;

-- name: get_protocol_by_id
SELECT *
FROM Protocols
WHERE id = :id;

-- name: list_protocol_cells
SELECT *
FROM Protocol_Cells
WHERE protocol_id = :protocol_id
ORDER BY cell_index ASC;

-- name: list_succeeded_group_jobs
SELECT job_id
FROM Jobs
WHERE trial = :trial
  AND candidate = :candidate_id
  AND protocol = :protocol_id
  AND kind = :kind
  AND status = :status
ORDER BY rowid ASC;

-- name: get_latest_group_measurement
SELECT *
FROM Measurements
WHERE trial = :trial
  AND subject = :candidate_id
  AND protocol = :protocol_id
ORDER BY id DESC
LIMIT 1;

-- name: list_trial_candidates
SELECT DISTINCT candidate
FROM Jobs
WHERE trial = :trial
  AND protocol = :protocol_id
  AND kind = :kind
ORDER BY candidate ASC;

-- name: list_group_jobs
SELECT *
FROM Jobs
WHERE trial = :trial
  AND candidate = :candidate_id
  AND protocol = :protocol_id
  AND kind = :kind
ORDER BY rowid ASC;

-- name: update_accuracy_job_settled
UPDATE Jobs
SET status = :status,
    accuracy_value = :accuracy_value,
    passed_accuracy = :passed_accuracy
WHERE job_id = :job_id AND status = 'Dispatched';

-- name: insert_job
INSERT INTO Jobs (
    job_id, round, candidate, protocol, trial, kind,
    measurement, baseline_candidate, baseline_measurement,
    accuracy_value, passed_accuracy, status
) VALUES (
    :job_id, :round, :candidate, :protocol, :trial, :kind,
    NULL, :baseline_candidate, :baseline_measurement,
    :accuracy_value, :passed_accuracy, :status
);

-- name: list_non_failed_candidate_round_trials
SELECT DISTINCT trial
FROM Jobs
WHERE candidate = :candidate_id
  AND round = :round_id
  AND kind = :kind
  AND status != :failed_status
  AND trial IS NOT NULL
ORDER BY rowid ASC;

-- name: get_qualifying_round_e2e_win
SELECT d.id
FROM Decisions d
JOIN Measurements sm ON sm.id = d.subject_measurement
JOIN Measurements rm ON rm.id = d.reference_measurement
WHERE d.round = :round_id
  AND d.is_e2e = 1
  AND sm.subject = :candidate_id
  AND d.verdict = :win_verdict
  AND (
      d.reference_measurement = :current_baseline_id
      OR (
          rm.subject = :champion_id
          AND rm.protocol = :protocol_id
          AND rm.trial = sm.trial
      )
  )
ORDER BY d.id DESC
LIMIT 1;

-- name: get_campaign_job
SELECT j.*, p.compute_profile AS compute_profile
FROM Jobs j
JOIN Candidates c ON c.id = j.candidate
JOIN Protocols p ON p.id = j.protocol
WHERE j.job_id = :job_id AND c.campaign_id = :campaign_id;

-- name: list_candidate_in_flight_e2e_or_accuracy_jobs
SELECT job_id, kind
FROM Jobs
WHERE candidate = :candidate_id
  AND kind IN (:e2e_kind, :accuracy_kind)
  AND status = :status
ORDER BY rowid ASC;

-- name: get_latest_subject_protocol_measurement
SELECT *
FROM Measurements
WHERE subject = :subject_id AND protocol = :protocol_id
ORDER BY id DESC
LIMIT 1;

-- name: list_candidate_succeeded_accuracy_jobs
SELECT job_id, accuracy_value, passed_accuracy
FROM Jobs
WHERE candidate = :candidate_id
  AND protocol = :protocol_id
  AND kind = :kind
  AND status = :status
ORDER BY rowid DESC;

-- name: set_protocol_accuracy_relative_to
UPDATE Protocols
SET accuracy_gate_relative_to = :relative_to
WHERE id = :id;

-- name: set_job_passed_accuracy
UPDATE Jobs
SET passed_accuracy = :passed_accuracy
WHERE job_id = :job_id;

-- name: anchor_campaign_baseline
UPDATE Campaigns
SET champion = :champion,
    entry_baseline = :entry_baseline,
    current_baseline = :current_baseline,
    state = :state
WHERE id = :id AND state = 'Unanchored';

-- name: update_round_state
UPDATE Rounds
SET state = :state
WHERE id = :id AND state = 'Open';

-- name: update_campaign_after_round
UPDATE Campaigns
SET champion = :champion,
    current_baseline = :current_baseline,
    num_consecutive_barren_rounds = :barren_streak
WHERE id = :id;

-- name: list_promotable_hypotheses_on_path
SELECT h.id AS hyp_id,
       h.state AS hyp_state,
       MIN(hc.candidate_id) AS impl_cid
FROM Hypotheses h
JOIN Hypothesis_Candidates hc ON hc.hypothesis_id = h.id
WHERE hc.candidate_id IN (SELECT value FROM json_each(:candidate_ids_json))
  AND h.state IN (:open_state, :refuted_state)
GROUP BY h.id, h.state
ORDER BY h.id ASC;

-- name: promote_hypothesis
UPDATE Hypotheses
SET state = :state
WHERE id = :id;

-- name: count_closed_rounds
SELECT COUNT(*) AS cnt
FROM Rounds
WHERE campaign = :campaign_id AND state != :open_state;

-- name: list_open_hypotheses
SELECT h.id, h.lever_kind, h.target_scope, h.short_claim
FROM Hypotheses h
JOIN Rounds r ON r.id = h.round_created
WHERE r.campaign = :campaign_id AND h.state = :open_state
ORDER BY h.id ASC;

-- name: get_campaign_round
SELECT id
FROM Rounds
WHERE id = :round_id AND campaign = :campaign_id;

-- name: search_hypotheses
SELECT h.*
FROM Hypotheses h
JOIN Rounds r ON r.id = h.round_created
WHERE r.campaign = :campaign_id
  AND (:hypothesis_id IS NULL OR h.id = :hypothesis_id)
  AND (:round_created IS NULL OR h.round_created = :round_created)
  AND (:lever_kind IS NULL OR h.lever_kind = :lever_kind)
  AND (:target_scope IS NULL OR h.target_scope = :target_scope)
  AND (:state IS NULL OR h.state = :state)
  AND (
      :op_layer_kind IS NULL
      OR EXISTS (
          SELECT 1
          FROM Hypothesis_Canonical_Ops hco
          WHERE hco.hypothesis_id = h.id
            AND hco.layer_kind = :op_layer_kind
            AND hco.operator = :op_operator
      )
  )
  AND (
      :has_edge_filter = 0
      OR EXISTS (
          SELECT 1
          FROM Hypothesis_Relayout_Edges hre
          WHERE hre.hypothesis_id = h.id
            AND hre.producer_layer_kind IS :edge_prod_lk
            AND hre.producer_operator IS :edge_prod_op
            AND hre.consumer_layer_kind IS :edge_cons_lk
            AND hre.consumer_operator IS :edge_cons_op
      )
  )
ORDER BY h.id ASC;

-- name: list_hypothesis_canonical_ops_for_ids
SELECT hypothesis_id, layer_kind, operator
FROM Hypothesis_Canonical_Ops
WHERE hypothesis_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY hypothesis_id ASC, op_index ASC;

-- name: list_hypothesis_relayout_edges_for_ids
SELECT hypothesis_id, producer_layer_kind, producer_operator,
       consumer_layer_kind, consumer_operator
FROM Hypothesis_Relayout_Edges
WHERE hypothesis_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY hypothesis_id ASC, edge_index ASC;

-- name: list_hypothesis_evidence_for_ids
SELECT hypothesis_id, source_type, locator, summary
FROM Hypothesis_Evidence
WHERE hypothesis_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY hypothesis_id ASC, evidence_index ASC;

-- name: list_hypothesis_code_refs_for_ids
SELECT hypothesis_id, code_ref
FROM Hypothesis_Code_Refs
WHERE hypothesis_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY hypothesis_id ASC, ref_index ASC;

-- name: list_hypothesis_candidates_for_hypotheses
SELECT hypothesis_id, candidate_id
FROM Hypothesis_Candidates
WHERE hypothesis_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY hypothesis_id ASC, candidate_id ASC;

-- name: list_reviews_for_hypotheses
SELECT *
FROM Reviews
WHERE hypothesis IN (SELECT value FROM json_each(:ids_json))
ORDER BY hypothesis ASC, id ASC;

-- name: search_candidates
SELECT *
FROM Candidates
WHERE campaign_id = :campaign_id
  AND (:candidate_id IS NULL OR id = :candidate_id)
  AND (:round_created IS NULL OR round = :round_created)
ORDER BY id ASC;

-- name: list_candidate_parents_for_ids
SELECT candidate_id, parent_id
FROM Candidate_Parents
WHERE candidate_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY candidate_id ASC, parent_index ASC;

-- name: list_hypothesis_candidates_for_candidates
SELECT candidate_id, hypothesis_id
FROM Hypothesis_Candidates
WHERE candidate_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY candidate_id ASC, hypothesis_id ASC;

-- name: search_measurements
SELECT m.*
FROM Measurements m
JOIN Candidates c ON c.id = m.subject
WHERE c.campaign_id = :campaign_id
  AND (:measurement_id IS NULL OR m.id = :measurement_id)
  AND (:candidate_id IS NULL OR m.subject = :candidate_id)
  AND (:trial IS NULL OR m.trial = :trial)
ORDER BY m.id ASC;

-- name: list_measurement_artifacts_for_ids
SELECT measurement_id, artifact_path
FROM Measurement_Artifacts
WHERE measurement_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY measurement_id ASC, artifact_index ASC;

-- name: list_measurement_jobs_for_ids
SELECT measurement_id, job_id
FROM Measurement_Jobs
WHERE measurement_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY measurement_id ASC, job_index ASC;

-- name: list_measurement_metrics_for_ids
SELECT measurement_id, cell_id, metric_name, value, n, stdev, min_val, max_val
FROM Measurement_Metrics
WHERE measurement_id IN (SELECT value FROM json_each(:ids_json))
ORDER BY measurement_id ASC, cell_id ASC, metric_name ASC;

-- name: search_decisions
SELECT d.*
FROM Decisions d
JOIN Measurements sm ON sm.id = d.subject_measurement
JOIN Candidates c ON c.id = sm.subject
WHERE c.campaign_id = :campaign_id
  AND (:decision_id IS NULL OR d.id = :decision_id)
  AND (:candidate_id IS NULL OR sm.subject = :candidate_id)
  AND (:round_id IS NULL OR d.round = :round_id)
ORDER BY d.id ASC;

-- name: search_jobs
SELECT j.*
FROM Jobs j
JOIN Candidates c ON c.id = j.candidate
WHERE c.campaign_id = :campaign_id
  AND (:job_id IS NULL OR j.job_id = :job_id)
  AND (:candidate_id IS NULL OR j.candidate = :candidate_id)
  AND (:trial IS NULL OR j.trial = :trial)
  AND (:kind IS NULL OR j.kind = :kind)
  AND (:status IS NULL OR j.status = :status)
ORDER BY j.rowid ASC;

-- name: search_reviews
SELECT rv.*
FROM Reviews rv
LEFT JOIN Candidates c ON c.id = rv.candidate
LEFT JOIN Hypotheses h ON h.id = rv.hypothesis
LEFT JOIN Rounds r ON r.id = h.round_created
WHERE (c.campaign_id = :campaign_id OR r.campaign = :campaign_id)
  AND (:review_id IS NULL OR rv.id = :review_id)
  AND (:candidate_id IS NULL OR rv.candidate = :candidate_id)
  AND (:hypothesis_id IS NULL OR rv.hypothesis = :hypothesis_id)
ORDER BY rv.id ASC;
