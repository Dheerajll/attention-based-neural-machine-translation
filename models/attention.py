import torch
import torch.nn as nn




'''
The attention mechanism we are going to use is Bahdaunau attention or Additive attention
this takes decoder's hidden state and a specific time step and the whole encoder intermediate
hidden states (from layer 2 in our case) but as we used bidirectional encoder we have different
dimension of hidden state for encoder and decoder, so we project both hidden states dimensions into 
one attention dimension.

Encoder outputs -> [B,S,1024] -> Projection -> [B,S,512]
Decoder hidden stae -> [B,512] -> Projection -> [B,S,512]

Earlier we have done so, for the final hidden states from encoder to 
initialize the decoder's hidden states.

'''

class BahdanauAttention(nn.Module):
    def __init__(
        self,
        encoder_dim=1024,
        decoder_dim=512,
        attention_dim=512
    ):
        super().__init__()

        self.encoder_projection = nn.Linear(
            encoder_dim, attention_dim, bias=False
        )

        self.decoder_projection = nn.Linear(
            decoder_dim, attention_dim, bias=False
        )

        self.energy = nn.Linear(
            attention_dim, 1, bias=False
        )

    def forward(self,decoder_hidden,encoder_outputs,source_mask):

        #Projected encoder and decoder representations

        encoder_projected = self.encoder_projection(encoder_outputs) # Key values : K
        decoder_projected = self.decoder_projection(decoder_hidden) # Query values : Q

        #Performing addition of K and Q
        combined = torch.tanh(encoder_projected + decoder_projected.unsqueeze(1))

        #[B,512] -> unsqueeze(1) ->[B,1,512]

        #Calculate energy score per encoder position

        scores = self.energy(combined).squeeze(-1)

        #[B,S,1] -> squeeze(-1) -> [B,S]

        #Prevent attention from looking at the padded positions

        scores = scores.masked_fill(~source_mask,torch.finfo(scores.dtype).min)

        #Converts scores into attention weights

        attention_weights = torch.softmax(scores,dim=1)

        #calculate the context vector from the original encoder outputs

        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        #context shape -> [B,1024]
        #attention weights shape -> [B,S]

        return context,attention_weights