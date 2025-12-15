import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Processor

class AudioExpert(nn.Module):
    def __init__(self, model_name="facebook/wav2vec2-base-960h"):
        super(AudioExpert, self).__init__()
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        
        # Freeze Wav2Vec2 (it's huge)
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
            
        self.classifier = nn.Sequential(
            nn.Linear(768, 256), # Wav2Vec2 base hidden size is 768
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, input_values):
        # input_values shape: (Batch, Sequence_Length)
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs.last_hidden_state # (Batch, Seq, 768)
        
        # Mean pooling over time dimension
        pooled_output = torch.mean(hidden_states, dim=1) # (Batch, 768)
        
        return self.classifier(pooled_output)

if __name__ == "__main__":
    # Test
    model = AudioExpert()
    # Dummy audio (1 second at 16k)
    dummy_input = torch.randn(1, 16000) 
    output = model(dummy_input)
    print(f"Audio Output: {output.item()}")
