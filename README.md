
# trait
ML featurizer and transformer tools


To install:	```pip install trait```

## Log-mel features

`log_mel` turns framed audio, `(n_frames, frame_length)`, into `(n_frames, n_mels)` features in dB, using numpy alone:

```python
import numpy as np
from trait import log_mel

sr = 16000
tone = np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
frames = tone[: 31 * 512].reshape(31, 512)
log_mel(frames, sr, n_mels=64).shape  # (31, 64)
```

The defaults (Slaney mel scale, unit-area filters, periodic Hann window) give what `librosa.feature.melspectrogram(center=False)` followed by `power_to_db(top_db=None)` gives; `mel_scale='htk'`, `norm=None`, `window=None` and `floor_db` change them. Framing is up to the caller. For a `frames -> features` step of a pipeline, use `functools.partial(log_mel, sr=16000)`.

