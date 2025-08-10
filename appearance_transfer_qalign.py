from typing import List, Optional, Callable
import torch
import torch.nn.functional as F
from config import RunConfig
from constants import OUT_INDEX, STRUCT_INDEX, STYLE_INDEX
from models.stable_diffusion import AppearanceTransferStableDiffusionPipeline
from utils import attention_utils
from utils.adain import masked_adain, adain
from utils.model_utils import get_stable_diffusion_model


class AppearanceTransferModel:

    def __init__(self, config: RunConfig, pipe: Optional[AppearanceTransferStableDiffusionPipeline] = None):
        self.config = config
        self.pipe = get_stable_diffusion_model() if pipe is None else pipe
        self.register_attention_control()
        self.latents_app, self.latents_struct = None, None
        self.zs_app, self.zs_struct = None, None
        self.image_app_mask_32, self.image_app_mask_64 = None, None
        self.image_struct_mask_32, self.image_struct_mask_64 = None, None
        self.enable_edit = False
        self.step = 0

    def set_latents(self, latents_app: torch.Tensor, latents_struct: torch.Tensor):
        self.latents_app = latents_app
        self.latents_struct = latents_struct

    def set_noise(self, zs_app: torch.Tensor, zs_struct: torch.Tensor):
        self.zs_app = zs_app
        self.zs_struct = zs_struct

    def set_masks(self, masks: List[torch.Tensor]):
        self.image_app_mask_32, self.image_struct_mask_32, self.image_app_mask_64, self.image_struct_mask_64 = masks

    
    def get_adain_callback(self):

        def callback(st: int, timestep: int, latents: torch.FloatTensor) -> Callable:
            self.step = st
            if self.config.adain_range.start <= self.step < self.config.adain_range.end:
                if self.config.use_masked_adain:
                    latents[0] = masked_adain(latents[0], latents[1], self.image_struct_mask_64, self.image_app_mask_64)
                else:
                    latents[0] = adain(latents[0], latents[1])

        return callback

    def register_attention_control(self):

        model_self = self

        class AttentionProcessor:

            def __init__(self, place_in_unet: str):
                self.place_in_unet = place_in_unet
                if not hasattr(F, "scaled_dot_product_attention"):
                    raise ImportError("AttnProcessor2_0 requires torch 2.0, to use it, please upgrade torch to 2.0.")

            def __call__(self,
                         attn,
                         hidden_states: torch.Tensor,
                         encoder_hidden_states: Optional[torch.Tensor] = None,
                         attention_mask=None,
                         temb=None,
                         perform_swap: bool = False):

                residual = hidden_states

                if attn.spatial_norm is not None:
                    hidden_states = attn.spatial_norm(hidden_states, temb)

                input_ndim = hidden_states.ndim

                if input_ndim == 4:
                    batch_size, channel, height, width = hidden_states.shape
                    hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

                batch_size, sequence_length, _ = (
                    hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
                )

                if attention_mask is not None:
                    attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
                    attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

                if attn.group_norm is not None:
                    hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

                query = attn.to_q(hidden_states)

                is_cross = encoder_hidden_states is not None
                if not is_cross:
                    encoder_hidden_states = hidden_states
                elif attn.norm_cross:
                    encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

                key = attn.to_k(encoder_hidden_states)
                value = attn.to_v(encoder_hidden_states)

                inner_dim = key.shape[-1]
                head_dim = inner_dim // attn.heads
                should_mix = False
                
                # Eq.6
                def masked_softmax(matrix):
                    mask = matrix != 0                        
                    masked_matrix = matrix.clone()
                    masked_matrix[~mask] = float('-inf')   
                    result = F.softmax(masked_matrix, dim=1) 
                    result[~mask] = 0                        
                    return result
                
                def cosinebase_pick_topk_indices(k,feat_src_flattened,feat_trg_flattened_trans):
                    # Eq.3
                    cosine_sim = torch.mm(feat_src_flattened,feat_trg_flattened_trans)
                    _, indices = torch.topk(cosine_sim, k=k, dim=1, largest=True)
                    permutation_matrix = torch.zeros_like(cosine_sim)

                    rows = indices.flatten()
                    cols = torch.arange(permutation_matrix.size(1), device=cosine_sim.device).repeat_interleave(k)
                    # Eq.4
                    permutation_matrix[rows, cols] = 1.0 / k
                    permutation_matrix_softmax = masked_softmax(permutation_matrix)

                    row_sum = permutation_matrix_softmax.sum(dim=1)
                    zero_row_indices = (row_sum == 0).nonzero(as_tuple=True)[0]  
                    # Eq.5                  
                    permutation_matrix_softmax[zero_row_indices, zero_row_indices] = 1

                    return permutation_matrix_softmax, indices, rows, cols                


                if perform_swap and not is_cross and "up" in self.place_in_unet and model_self.enable_edit:
                    sd_feat_src = query.clone().view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
                    sd_feat_src = torch.mean(sd_feat_src, dim=1)
                    sd_feat_src = sd_feat_src.transpose(1,2)

                    b, c, n = sd_feat_src.shape
                    dim_size = int(n**0.5)
                    sd_feat_src = sd_feat_src.view(b, c, dim_size, dim_size) 
                    sd_feat_src = F.normalize(sd_feat_src.squeeze(), p=2, dim=0) 
                    feat_dim = sd_feat_src.shape[1]

                    rec_feat = sd_feat_src[STYLE_INDEX]
                    tar_feat = sd_feat_src[STRUCT_INDEX] 

                    feat_src_flattened = rec_feat.permute(1, 2, 0).reshape(-1, feat_dim)
                    feat_trg_flattened = tar_feat.permute(1, 2, 0).reshape(-1, feat_dim)
                    feat_trg_flattened_trans = feat_trg_flattened.transpose(0,1)
                    # set k parameter
                    k = 3
                    permutation_matrix_softmax, indices , rows, cols = cosinebase_pick_topk_indices(k,feat_src_flattened,feat_trg_flattened_trans)
                    
                    sd_feat_tar_key = key.clone().view(batch_size, attn.heads, dim_size, dim_size,head_dim) 
                    sd_feat_tar_value = value.clone().view(batch_size, attn.heads, dim_size, dim_size,head_dim) 

                    key_recon = sd_feat_tar_key[STYLE_INDEX]
                    value_recon = sd_feat_tar_value[STYLE_INDEX]
                    
                    if attention_utils.should_mix_keys_and_values(model_self, hidden_states):
                        should_mix = True
                        if model_self.step % 5 == 0 and model_self.step < 40:
                            key[OUT_INDEX] = key[STRUCT_INDEX]
                            value[OUT_INDEX] = value[STRUCT_INDEX]
                        else:
                            permutation_matrix_expanded = permutation_matrix_softmax.unsqueeze(0).expand(8, -1, -1)
                            head, n,n, dim = key_recon.shape
                            
                            key_recon = key_recon.view(head, n*n,dim)
                            # Eq.7
                            modified_data_feature_key = torch.bmm(permutation_matrix_expanded, key_recon)

                            value_recon = value_recon.view(head, n*n,dim)
                            # Eq.8
                            modified_data_feature_value = torch.bmm(permutation_matrix_expanded, value_recon)

                            key[OUT_INDEX] = modified_data_feature_key.view(n*n,head*dim)
                            value[OUT_INDEX] = modified_data_feature_value.view(n*n,head*dim)

                query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
                key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
                value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

                hidden_states, attn_weight = attention_utils.compute_scaled_dot_product_attention(
                    query, key, value,
                    edit_map=perform_swap and model_self.enable_edit and should_mix,
                    is_cross=is_cross,
                    contrast_strength=model_self.config.contrast_strength,
                )

                hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
                hidden_states = hidden_states.to(query[OUT_INDEX].dtype)

                hidden_states = attn.to_out[0](hidden_states)
                hidden_states = attn.to_out[1](hidden_states)

                if input_ndim == 4:
                    hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

                if attn.residual_connection:
                    hidden_states = hidden_states + residual

                hidden_states = hidden_states / attn.rescale_output_factor

                return hidden_states

        def register_recr(net_, count, place_in_unet):
            if net_.__class__.__name__ == 'ResnetBlock2D':
                pass
            if net_.__class__.__name__ == 'Attention':
                net_.set_processor(AttentionProcessor(place_in_unet + f"_{count + 1}"))
                return count + 1
            elif hasattr(net_, 'children'):
                for net__ in net_.children():
                    count = register_recr(net__, count, place_in_unet)
            return count

        swap_att_count = 0
        sub_nets = self.pipe.unet.named_children()
        for net in sub_nets:
            if "down" in net[0]:
                swap_att_count += register_recr(net[1], 0, "down")
            elif "up" in net[0]:
                swap_att_count += register_recr(net[1], 0, "up")
            elif "mid" in net[0]:
                swap_att_count += register_recr(net[1], 0, "mid")
