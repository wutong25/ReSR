import math

import torch as th


class SelectItem(th.nn.Module):
    def __init__(self, item_index):
        super(SelectItem, self).__init__()
        self._name = 'selectitem'
        self.item_index = item_index

    def forward(self, inputs):
        return inputs[self.item_index]


class AttentionPooling(th.nn.Module):
    def __init__(
            self,
            in_dim: int,
            hidden_size: int):
        """
        AttentionPoolingBlock
        """
        super().__init__()
        self.attention = th.nn.Sequential(
            th.nn.Linear(in_dim, hidden_size),
            th.nn.LayerNorm(hidden_size),
            th.nn.GELU(),
            th.nn.Linear(hidden_size, 1)
        )
        self._weights = None

    @property
    def attn_weights(
            self
    ):
        return self._weights

    def forward(
            self,
            hidden_states: th.Tensor,
            masks: th.Tensor = None
    ):
        """
        :param hidden_states: [batch,seq_len,dim]
        :param masks: bool tensor [batch,seq_len]
        :return: converge_representations [batch,dim]
        """
        weight = self.attention(hidden_states).squeeze()
        if masks is not None:
            masks = masks.bool()
            weight.masked_fill_(~masks, th.finfo(th.float).min)
        weight = th.nn.functional.softmax(weight, dim=-1)
        self._weights = weight
        weight = weight.unsqueeze(dim=1)
        converge_representations = th.bmm(weight, hidden_states).squeeze()
        return converge_representations


class MultiSpanContextualizer(th.nn.Module):
    def __init__(
            self,
            hidden_dim: int,
            kernel_sizes=(3, 5, 7),
            dropout_rate: float = 0.0,
    ):
        super().__init__()
        kernel_sizes = tuple(int(k) for k in kernel_sizes if int(k) > 0 and int(k) % 2 == 1)
        if len(kernel_sizes) == 0:
            raise ValueError("kernel_sizes must contain at least one positive odd integer.")

        self.branches = th.nn.ModuleList([
            th.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.activation = th.nn.GELU()
        self.dropout = th.nn.Dropout(p=dropout_rate)
        self.fusion = th.nn.Linear(hidden_dim * (len(kernel_sizes) + 1), hidden_dim)
        self.layer_norm = th.nn.LayerNorm(hidden_dim)

    def forward(
            self,
            hidden_states: th.Tensor,
    ):
        channel_first = hidden_states.transpose(1, 2)
        span_features = [
            self.activation(branch(channel_first)).transpose(1, 2)
            for branch in self.branches
        ]
        fused = th.cat([hidden_states, *span_features], dim=-1)
        fused = self.fusion(self.dropout(fused))
        return self.layer_norm(fused + hidden_states)


class LightweightMaskRefiner(th.nn.Module):
    def __init__(
            self,
            hidden_dim: int,
            num_classes: int = 2,
            kernel_sizes=(3, 5),
            dropout_rate: float = 0.0,
            residual_scale: float = 0.1,
            topk_ratio: float = 0.25,
            boundary_width: int = 1,
    ):
        super().__init__()
        kernel_sizes = tuple(int(k) for k in kernel_sizes if int(k) > 0 and int(k) % 2 == 1)
        if len(kernel_sizes) == 0:
            raise ValueError("kernel_sizes must contain at least one positive odd integer.")
        if topk_ratio <= 0.0 or topk_ratio > 1.0:
            raise ValueError("topk_ratio must be within (0, 1].")
        if int(boundary_width) < 0:
            raise ValueError("boundary_width must be non-negative.")

        input_dim = hidden_dim + num_classes + 1
        self.residual_scale = float(residual_scale)
        self.topk_ratio = float(topk_ratio)
        self.boundary_width = int(boundary_width)
        self.input_projection = th.nn.Linear(input_dim, hidden_dim)
        self.branches = th.nn.ModuleList([
            th.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.activation = th.nn.GELU()
        self.dropout = th.nn.Dropout(p=dropout_rate)
        self.fusion = th.nn.Linear(hidden_dim * (len(kernel_sizes) + 1), hidden_dim)
        self.layer_norm = th.nn.LayerNorm(hidden_dim)
        self.output_head = th.nn.Linear(hidden_dim, num_classes)
        th.nn.init.zeros_(self.output_head.weight)
        th.nn.init.zeros_(self.output_head.bias)
        self.latest_delta_penalty = None
        self.latest_candidate_mask = None
        self.latest_update_mask = None
        self.latest_uncertainty = None

    def _build_boundary_candidates(
            self,
            selection_probs: th.Tensor,
            valid_mask: th.Tensor,
    ):
        current_mask = selection_probs[..., 1] >= selection_probs[..., 0]
        candidate_mask = th.zeros_like(valid_mask, dtype=th.bool)

        for batch_idx in range(current_mask.shape[0]):
            valid_positions = valid_mask[batch_idx]
            valid_count = int(valid_positions.sum().item())
            if valid_count <= 0:
                continue

            current_selection = current_mask[batch_idx] & valid_positions
            local_candidates = th.zeros_like(valid_positions, dtype=th.bool)

            transitions = (
                valid_positions[1:]
                & valid_positions[:-1]
                & (current_selection[1:] != current_selection[:-1])
            )
            if transitions.any():
                local_candidates[1:] |= transitions
                local_candidates[:-1] |= transitions
            elif current_selection.any():
                local_candidates |= current_selection
            else:
                local_candidates |= valid_positions

            expanded_candidates = local_candidates.clone()
            for _ in range(self.boundary_width):
                left_neighbors = th.zeros_like(expanded_candidates, dtype=th.bool)
                right_neighbors = th.zeros_like(expanded_candidates, dtype=th.bool)
                left_neighbors[1:] = expanded_candidates[:-1]
                right_neighbors[:-1] = expanded_candidates[1:]
                expanded_candidates |= left_neighbors | right_neighbors

            candidate_mask[batch_idx] = expanded_candidates & valid_positions

        return candidate_mask & valid_mask

    def _build_update_mask(
            self,
            uncertainty: th.Tensor,
            candidate_mask: th.Tensor,
    ):
        update_mask = th.zeros_like(candidate_mask, dtype=th.bool)

        for batch_idx in range(uncertainty.shape[0]):
            candidate_count = int(candidate_mask[batch_idx].sum().item())
            if candidate_count <= 0:
                continue

            topk = max(1, int(math.ceil(candidate_count * self.topk_ratio)))
            candidate_scores = uncertainty[batch_idx].masked_fill(~candidate_mask[batch_idx], float("-inf"))
            top_indices = th.topk(candidate_scores, k=topk, dim=0).indices
            update_mask[batch_idx, top_indices] = True

        return update_mask & candidate_mask

    def forward(
            self,
            hidden_states: th.Tensor,
            selection_logits: th.Tensor,
            attention_mask: th.Tensor = None,
    ):
        selection_probs = th.softmax(selection_logits, dim=-1)
        keep_probability = selection_probs[..., 1:2]
        refinement_input = th.cat([hidden_states, selection_logits, keep_probability], dim=-1)
        base_states = self.activation(self.input_projection(refinement_input))

        channel_first = base_states.transpose(1, 2)
        refinement_features = [
            self.activation(branch(channel_first)).transpose(1, 2)
            for branch in self.branches
        ]

        fused = th.cat([base_states, *refinement_features], dim=-1)
        fused = self.fusion(self.dropout(fused))
        fused = self.layer_norm(fused + base_states)
        delta_logits = self.output_head(self.dropout(fused))

        if attention_mask is None:
            valid_mask = th.ones_like(selection_logits[..., 0], dtype=th.bool)
        else:
            valid_mask = attention_mask.to(dtype=th.bool)

        entropy = -(selection_probs * th.log(selection_probs.clamp_min(1e-8))).sum(dim=-1)
        candidate_mask = self._build_boundary_candidates(selection_probs, valid_mask)
        update_mask = self._build_update_mask(entropy, candidate_mask)
        gated_delta = delta_logits * update_mask[..., None].to(dtype=delta_logits.dtype)
        gated_delta = gated_delta * self.residual_scale

        active_values = gated_delta.masked_select(update_mask[..., None])
        if active_values.numel() > 0:
            self.latest_delta_penalty = active_values.pow(2).mean()
        else:
            self.latest_delta_penalty = delta_logits.new_tensor(0.0)
        self.latest_candidate_mask = candidate_mask
        self.latest_update_mask = update_mask
        self.latest_uncertainty = entropy

        return selection_logits + gated_delta


class FactorAnnealer:
    def __init__(
            self,
            factor: float,
            decay_callback
    ):
        self.factor = factor
        self.decay_callback = decay_callback
        self.current_step = 0
        self._current_factor = factor

    def step(self):
        decay_factor = self.decay_callback(self.current_step)
        self.current_step += 1
        self._current_factor = self.factor * decay_factor
        return self._current_factor

    @property
    def current_factor(self):
        return self._current_factor
