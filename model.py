# model.py
import torch
import torch.nn as nn

class SignLanguageModel(nn.Module):
    def __init__(self, input_dim=126, hidden_dim=256, num_classes=10):
        super(SignLanguageModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths):
        # Pack padded sequence
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.lstm(packed)  # hn: (2, batch, hidden_dim)
        out = torch.cat((hn[-2], hn[-1]), dim=1)  # concat both directions
        return self.fc(out)
