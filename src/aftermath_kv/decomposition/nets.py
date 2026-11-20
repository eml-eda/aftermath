import torch
import torch.nn as nn


class MLP_Vanilla(nn.Module):
    def __init__(
        self, 
        d_model=128,      # dimensione Llama3 
        max_rank=128,      # rank massimo
        hidden_dim=2048
    ):
        super().__init__()
        
        # Input: statistiche di K
        # Usa solo mean e variance per iniziare (semplice)
        input_dim = d_model + d_model  # mean + diagonal di cov
        
        # MLP semplice ma profondo
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        
        # Output: genera matrice U grezzo
        self.projection_head = nn.Linear(
            hidden_dim // 2, 
            d_model * max_rank
        )
        
        self.d_model = d_model
        self.max_rank = max_rank
        
    def forward(self, K):
        """
        K: [seq_len, d_model]
        Returns: U ortogonale [d_model, max_rank]
        """
        # Keep the statistics path and QR in fp32 for numerical stability.
        K = K.float()

        # Calcola statistiche (semplici per iniziare)
        mean_K = K.mean(dim=0)  # [d_model]
        var_K = K.var(dim=0)     # [d_model]
        
        # Concatena features
        features = torch.cat([mean_K, var_K], dim=0)  # [2*d_model]
        
        # Passa attraverso MLP
        h = self.encoder(features)
        
        # Genera U grezzo
        U_flat = self.projection_head(h)
        U_raw = U_flat.reshape(self.d_model, self.max_rank)
        
        # CRITICO: Ortogonalizza con QR
        U_ortho, _ = torch.linalg.qr(U_raw)
        
        return U_ortho.float()
