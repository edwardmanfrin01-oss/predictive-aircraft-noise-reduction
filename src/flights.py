from pathlib import Path
import csv
import numpy as np
import soundfile as sf
from cabin import predict, reduction

delays = [0,10,50,100,150,200]
for path in Path('recordings').glob('*.wav'):
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        print(path, rate, len(stream)/rate, flush=True)
        with path.with_suffix('.csv').open('w',newline='') as out:
            writer = csv.writer(out)
            writer.writerow(['start_s','delay_ms','low_dB','total_dB','active_pct','total_1ms_late_dB'])
            for start in [5, 35, 65]:
                stream.seek(start*rate)
                samples = stream.read(20*rate,always_2d=True)[:,0]
                assert len(samples)==20*rate, "Incomplete file"
                pair = predict(samples,rate,delays)
                active = 100*np.mean(np.any((pair[0,0]!=pair[1,0]).reshape(-1,round(.02*rate)),axis=1))
                shift = round(.001*rate)
                actual = pair[0,:,shift:]
                anti = (pair[1]-pair[0])[:,:-shift]
                late = reduction(np.array([actual,actual+anti]),rate)
                for index,(delay,low,total) in enumerate(zip(delays,reduction(pair,rate,True),reduction(pair,rate))):
                    writer.writerow([start,delay,low,total,active,late[index]])
                print(start,active,reduction(pair,rate,True),reduction(pair,rate),flush=True)

