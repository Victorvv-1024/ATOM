import json
import os
import pickle
import re
from collections import defaultdict
from typing import Dict, Optional, Sequence

import numpy as np
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log
from terminaltables import AsciiTable

from embodiedqa.registry import METRICS

_ARTICLES = {'a', 'an', 'the'}


def _answer_tokens(answer: str) -> frozenset:
    """Lowercase, strip punctuation and articles, return the token set."""
    answer = re.sub(r'[^a-z0-9 ]', ' ', answer.lower())
    return frozenset(t for t in answer.split() if t not in _ARTICLES)


def _refined_match(pred_tokens: frozenset, gt_tokens: frozenset) -> bool:
    """Refined exact match: one normalized answer contains the other."""
    if not pred_tokens or not gt_tokens:
        return False
    return pred_tokens <= gt_tokens or gt_tokens <= pred_tokens


@METRICS.register_module()
class SQAMetric(BaseMetric):
    """Answer accuracy for SQA3D and Real-3DQA.

    Reports exact match EM@k (the top-k answers contain a ground-truth answer)
    and refined exact match EM_R (the top-1 answer and a ground-truth answer
    match after normalization, or one contains the other).

    Args:
        topk (Sequence[int]): k values for EM@k.
        question_type_analysis (bool): Also report EM@1 per question type.
        result_dir (str): If set, write ``predictions.json`` here.
        dump_raw_scores (bool): Also write ``raw_scores.pkl`` with the final,
            language and per-branch logits of every question (needs
            ``result_dir``).
    """

    def __init__(self,
                 topk: Sequence[int] = (1, 10),
                 question_type_analysis: bool = True,
                 result_dir: str = '',
                 dump_raw_scores: bool = False,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(prefix=prefix, collect_device=collect_device)
        self.topk = list(topk)
        self.question_type_analysis = question_type_analysis
        self.result_dir = result_dir
        self.dump_raw_scores = dump_raw_scores

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        for data_sample in data_samples:
            pred = dict(pred_scores=data_sample['pred_scores'].cpu())
            if self.dump_raw_scores:
                pred['lang_logits'] = data_sample['lang_logits'].cpu()
                pred['branch_logits'] = {
                    k: v.cpu() for k, v in data_sample['branch_logits'].items()}
            self.results.append((data_sample['eval_ann_info'], pred))

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()
        annotations, preds = zip(*results)
        candidates = self.dataset_meta['answer_candidates']
        cand_tokens = [_answer_tokens(c) for c in candidates]

        hits = defaultdict(int)
        counts = defaultdict(int)
        records = []
        for ann, pred in zip(annotations, preds):
            gt = np.asarray(ann['gt_answer_labels'])
            gt_idx = np.flatnonzero(gt)
            order = pred['pred_scores'].argsort(descending=True)[:max(self.topk)].tolist()
            for k in self.topk:
                hits[f'EM@{k}'] += int(gt[order[:k]].any())
            em = bool(gt[order[0]])
            hits['EM_R'] += int(em or any(
                _refined_match(cand_tokens[order[0]], cand_tokens[i]) for i in gt_idx))
            if self.question_type_analysis:
                qtype = ann['question_type']
                counts[qtype] += 1
                hits[qtype] += int(em)
            records.append(dict(question_id=ann['question_id'],
                                question=ann['question'],
                                answer_top10=[candidates[i] for i in order[:10]],
                                gt_answer=[candidates[i] for i in gt_idx]))

        n = len(annotations)
        metrics = {f'EM@{k}': hits[f'EM@{k}'] / n for k in self.topk}
        metrics['EM_R'] = hits['EM_R'] / n
        for qtype in sorted(counts):
            metrics[qtype] = hits[qtype] / counts[qtype]

        table = AsciiTable([list(metrics), [f'{v:.4f}' for v in metrics.values()]])
        print_log('\n' + table.table, logger=logger)

        if self.result_dir:
            os.makedirs(self.result_dir, exist_ok=True)
            with open(os.path.join(self.result_dir, 'predictions.json'), 'w') as f:
                json.dump(records, f, indent=2)
            if self.dump_raw_scores:
                self._dump_raw_scores(annotations, preds)
        return metrics

    def _dump_raw_scores(self, annotations, preds) -> None:
        raw = {}
        for ann, pred in zip(annotations, preds):
            raw[ann['question_id']] = dict(
                question=ann['question'],
                question_type=ann['question_type'],
                gt_answer_labels=np.asarray(ann['gt_answer_labels'], dtype=np.int8),
                pred_scores=pred['pred_scores'].numpy().astype(np.float32),
                lang_logits=pred['lang_logits'].numpy().astype(np.float32),
                branch_logits={k: v.numpy().astype(np.float32)
                               for k, v in pred['branch_logits'].items()})
        with open(os.path.join(self.result_dir, 'raw_scores.pkl'), 'wb') as f:
            pickle.dump(raw, f, protocol=pickle.HIGHEST_PROTOCOL)
