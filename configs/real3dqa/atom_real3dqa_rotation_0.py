# Zero-shot evaluation of an SQA3D-trained ATOM checkpoint on Real-3DQA (rotation_0).
_base_ = ['../atom_sqa3d.py']

test_dataloader = dict(
    dataset=dict(
        question_file='real3dqa/converted/sqa/rotation_0_questions_scannetv2.json',
        answer_file='real3dqa/converted/sqa/rotation_0_annotations_scannetv2.json'))

test_evaluator = dict(
    type='SQAMetric',
    question_type_analysis=False,
    dump_raw_scores=True)
