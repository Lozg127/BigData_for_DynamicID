import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.lora import LoRALinearLayer
import math

class SAAProcessor(nn.Module):
    def __init__(
            self, 
            hidden_size, 
            cross_attention_dim=None, 
            rank=4, 
            network_alpha=None, 
            lora_scale=1.0, 
            scale=1.0, 
            num_tokens=16, # Khớp với số queries trong ProjPlusModel của bạn
        ):
        super().__init__()
        self.rank = rank
        self.lora_scale = lora_scale
        self.num_tokens = num_tokens

        # 1. Các lớp LoRA cho Cross Attention (Văn bản)
        self.to_q_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        self.to_k_lora = LoRALinearLayer(cross_attention_dim or hidden_size, hidden_size, rank, network_alpha)
        self.to_v_lora = LoRALinearLayer(cross_attention_dim or hidden_size, hidden_size, rank, network_alpha)
        self.to_out_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        
        # 2. Các lớp cho SAA (Khuôn mặt - IP-Adapter)
        self.id_scale = scale 
        self.to_k_ip = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        
        # Các biến điều khiển
        self.id_num = 1
        self.activate_query = True
        self.bbox = None
        self.root_img_width = None
        self.root_img_height = None
        self.count = 0
        self.infer_end = 100 
        self.infer_scale = 1.0

    def compute_activate_weight(self, score, bboxs):
        """Tính toán map kích hoạt để xác định vùng tiêm face feature."""
        bsz, num_heads, query_len, _ = score.shape
        if bboxs is None or len(bboxs) == 0:
            return score, torch.ones((bsz, query_len), device=score.device, dtype=score.dtype)

        side = int(math.sqrt(query_len))
        if self.root_img_width is None or self.root_img_height is None:
            width = height = side
        else:
            ratio = math.sqrt((self.root_img_width * self.root_img_height) / query_len)
            width, height = int(self.root_img_width / ratio), int(self.root_img_height / ratio)
            
        weight = score.permute(0, 2, 1, 3).reshape(bsz, query_len, -1).sum(dim=-1)
        min_vals = weight.min(dim=1, keepdim=True).values
        max_vals = weight.max(dim=1, keepdim=True).values
        activate_weight = (weight - min_vals) / (max_vals - min_vals + 1e-6)
        
        # Chỉ kích hoạt trong số bước inference quy định
        current_scale = self.infer_scale if self.count < self.infer_end else 0
        self.count += 1
        
        activate_weight[activate_weight < 0.3] = 0
        activate_weight = activate_weight.reshape(bsz, height, width)
            
        score = score.reshape(bsz, num_heads, height, width, -1)
        for idx, bbox in enumerate(bboxs):
            y_min, x_min, y_max, x_max = bbox
            y_min, x_min = int(y_min * height), int(x_min * width)
            y_max, x_max = int(y_max * height), int(x_max * width)
            activate_weight[:, y_min:y_max, x_min:x_max] += current_scale
            
        return score.reshape(bsz, num_heads, query_len, -1), activate_weight.reshape(bsz, query_len)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        else:
            batch_size = hidden_states.shape[0]

        # Tách biệt Text Features và Face Features (ip_hidden_states)
        if encoder_hidden_states is not None:
            # Face features nằm ở cuối tensor do ProjPlusModel tạo ra
            end_pos = encoder_hidden_states.shape[1] - self.num_tokens * self.id_num
            face_hidden_states = encoder_hidden_states[:, end_pos:, :]
            text_hidden_states = encoder_hidden_states[:, :end_pos, :]
        else:
            face_hidden_states = None
            text_hidden_states = hidden_states

        # --- PHẦN 1: CROSS ATTENTION TRUYỀN THỐNG (Dành cho Text) ---
        query = attn.to_q(hidden_states) + self.lora_scale * self.to_q_lora(hidden_states)
        
        # Nếu có norm cho encoder
        if attn.norm_cross and text_hidden_states is not None:
            text_hidden_states = attn.norm_encoder_hidden_states(text_hidden_states)

        key_text = attn.to_k(text_hidden_states) + self.lora_scale * self.to_k_lora(text_hidden_states)
        value_text = attn.to_v(text_hidden_states) + self.lora_scale * self.to_v_lora(text_hidden_states)

        # Tính toán Attention Text
        head_dim = query.shape[-1] // attn.heads
        q = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        k_t = key_text.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        v_t = value_text.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # Sử dụng Scaled Dot-Product Attention tiêu chuẩn cho Text
        hidden_states = F.scaled_dot_product_attention(q, k_t, v_t, attn_mask=attention_mask, dropout_p=0.0)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)

        # --- PHẦN 2: SAA (Chỉ dành cho Face Features) ---
        if face_hidden_states is not None:
            # Project face features sang không gian của UNet
            ip_key = self.to_k_ip(face_hidden_states).view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_value = self.to_v_ip(face_hidden_states).view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            # Tính toán ma trận Attention SAA
            ip_scale = 1 / math.sqrt(math.sqrt(head_dim))
            ip_score = (q * ip_scale) @ (ip_key * ip_scale).transpose(-2, -1)
            
            # Chỉ SAA mới sử dụng cơ chế activate_weight (tiêm dựa trên map ngữ nghĩa)
            if self.activate_query:
                ip_score, activate_weight = self.compute_activate_weight(ip_score, self.bbox)
            else:
                activate_weight = torch.ones((batch_size, q.shape[2]), device=query.device, dtype=query.dtype)
            
            ip_attn_weight = torch.softmax(ip_score.float(), dim=-1).type(query.dtype)
            ip_res = (ip_attn_weight @ ip_value).transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
            
            # "Tiêm" đặc trưng khuôn mặt vào hidden_states đã có text
            hidden_states = hidden_states + self.id_scale * (activate_weight.unsqueeze(-1) * ip_res)

        # --- PHẦN 3: OUTPUT ---
        hidden_states = attn.to_out[0](hidden_states) + self.lora_scale * self.to_out_lora(hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        
        if attn.residual_connection:
            hidden_states = hidden_states + residual
            
        return hidden_states / attn.rescale_output_factor

# Processor dành cho Self-Attention (không tham gia tiêm Face)
class SAProcessor(nn.Module):
    def __init__(self, hidden_size=None, cross_attention_dim=None, rank=4, network_alpha=None, lora_scale=1.0):
        super().__init__()
        self.rank = rank
        self.lora_scale = lora_scale
        self.to_q_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        self.to_k_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        self.to_v_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)
        self.to_out_lora = LoRALinearLayer(hidden_size, hidden_size, rank, network_alpha)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        else:
            batch_size = hidden_states.shape[0]

        query = attn.to_q(hidden_states) + self.lora_scale * self.to_q_lora(hidden_states)
        key = attn.to_k(hidden_states) + self.lora_scale * self.to_k_lora(hidden_states)
        value = attn.to_v(hidden_states) + self.lora_scale * self.to_v_lora(hidden_states)

        head_dim = query.shape[-1] // attn.heads
        q = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        k = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        v = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        hidden_states = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states) + self.lora_scale * self.to_out_lora(hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        
        return hidden_states / attn.rescale_output_factor
