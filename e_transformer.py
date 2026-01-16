import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class positional_embeddings(nn.Module):
    def __init__(self, dropout= 0.1, d_model= 512, max_len= 5000):
        super().__init__()
        #x shape-> [batch, seq_len, d_model]
        self.dropout= nn.Dropout(p=dropout)
        position= torch.arange(max_len).unsqueeze(1)
        div_term=torch.exp(torch.arange(0, d_model, 2)*(-math.log(10000.0)/d_model))
        pe= torch.zeros(max_len, d_model)
        pe[:, 0::2]= torch.sin(position*div_term)
        pe[:, 1::2]= torch.cos(position*div_term)
        pe= pe.unsqueeze(0)
        #pe shape-> [1, max_len, d_model]
        self.register_buffer('pe', pe)
        
            
    def forward(self, x):

        x= x+ self.pe[:, :x.size(1), :]
        return self.dropout(x)


def scaled_dot_product_attention(q, k, v, mask= None, dropout= None):
    d_k= k.size()[-1]
    scores= torch.matmul(q, k.transpose(-2, -1))/math.sqrt(d_k)
# seq_len of q, k and v{shape[-2]} may not be identical. 
    if mask is not None:
        scores= scores.masked_fill(mask== 0, float('-inf'))
    attn_scores= F.softmax(scores, dim=-1)

    if dropout is not None:
        attn_scores= dropout(attn_scores)
    output= torch.matmul(attn_scores, v)
    return output

class MultiHead_Attention(nn.Module):
    def __init__(self, dropout= 0.1, d_model= 512, n_heads= 8):
        super().__init__()
        self.d_k= d_model//n_heads
        self.n_heads= n_heads
        self.d_model= d_model
        
        self.q_layer= nn.Linear(d_model, d_model)
        self.k_layer= nn.Linear(d_model, d_model)
        self.v_layer= nn.Linear(d_model, d_model)
        self.final_layer= nn.Linear(d_model, d_model)
        self.dropout= nn.Dropout(dropout)

    def transpose(self, x):
        #shape -> [B, L, D]
        new_shape= x.size()[:-1] + (self.n_heads, self.d_k)
        #shape-> [B, L, H, D_K]
        x= x.view(new_shape)
        return x.transpose(1, 2)
        #shape -> [B, H, L, D_K]

    def combine(self, x):
        x= x.transpose(1, 2).contiguous()
        #shape -> [B, L, H, D_K]
        new_shape= x.size()[:-2] + (self.d_model,)
        #shape -> [B, L, D]
        return x.view(new_shape)

    def forward(self, q, k, v, mask=None):
        q= self.q_layer(q)
        k= self.k_layer(k)
        v= self.v_layer(v)

        q=self.transpose(q)
        k= self.transpose(k)
        v= self.transpose(v)

        output= scaled_dot_product_attention(q, k, v, mask= mask, dropout= self.dropout)
        output= self.combine(output)
        return self.final_layer(output)
        

class feedforward_network(nn.Module):
    def __init__(self, d_model= 512, d_ff= 2048, dropout= 0.1):
        super().__init__()
        self.w_1= nn.Linear(d_model, d_ff)
        self.w_2= nn.Linear(d_ff, d_model)
        self.dropout= nn.Dropout(dropout)

    def forward(self, x):
        x= self.w_1(x)
        # x expanded from 512 to 2048
        x= F.relu(x)
        # Non-linearity introduced
        x= self.dropout(x)

        x= self.w_2(x)

        return x
        
class EncoderLayer(nn.Module):
    def __init__(self, d_model= 512, n_heads= 8, d_ff= 2048, dropout= 0.1):
        super().__init__()
        self.self_attn= MultiHead_Attention(dropout= dropout, d_model= d_model, n_heads= n_heads)
        self.feed_forward= feedforward_network(d_model= d_model, d_ff= d_ff, dropout= dropout)

        self.dropout1= nn.Dropout(dropout)
        self.dropout2= nn.Dropout(dropout)
        self.norm1= nn.LayerNorm(d_model)
        self.norm2= nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        #post-normalisation applied
        #x_out= norm(x + sublayer(x))
        attn_output= self.self_attn(x, x, x, mask)
        x= self.norm1(x + self.dropout1(attn_output))

        ffn_output= self.feed_forward(x)
        x= self.norm2(x + self.dropout2(ffn_output))

        return x
        
       
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model= 512, N=6, n_heads= 8, max_len= 5000, d_ff= 2048, dropout= 0.1):
        super().__init__()
        self.d_model= d_model
        self.embeddings= nn.Embedding(vocab_size, d_model)
        self.pe= positional_embeddings(dropout= dropout, d_model= d_model, max_len= max_len)

        self.layers= nn.ModuleList([
            EncoderLayer(d_model= d_model, n_heads= n_heads, d_ff= d_ff, dropout= dropout)
        for _ in range(N)])
        self.norm= nn.LayerNorm(d_model)

    def forward(self, src, src_mask= None):
        x= self.embeddings(src) * math.sqrt(self.d_model)
        x= self.pe(x)
        for layer in self.layers:
            x= layer(x, src_mask)
        x= self.norm(x)

        return x
        

#model converts token IDs to contextual token vectors