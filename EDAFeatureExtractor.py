import pickle
import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.signal import resample_poly,butter,sosfiltfilt
from scipy.signal import welch
from scipy.stats import median_abs_deviation
from dataclasses import dataclass
from scipy.integrate import trapezoid
SAMPLE_FREQUENCY=20
SAMPLE_RATE=700
WINDOW_SIZE=60*SAMPLE_FREQUENCY
STEP_SIZE=30*SAMPLE_FREQUENCY
with open("/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S16/S16.pkl",'rb') as f:
    data = pickle.load(f,encoding='latin1')

def calculate_snr(raw, filtered):
    noise = raw - filtered
    signal = filtered - np.mean(filtered)

    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    return 10 * np.log10(
        (signal_power + 1e-12) /
        (noise_power + 1e-12)
    )
def detect_artifacts(signal, factor=12):

    diff = np.diff(signal, prepend=signal[0])

    median = np.median(diff)
    mad = median_abs_deviation(diff)

    threshold = factor * max(mad, 1e-8)

    return np.abs(diff - median) > threshold


def extract_features(eda, tonic, phasic, amplitudes,
                     rise_times, peak_count, snr_db,
                     movement_ratio, fs=20):

    # Remove invalid values returned by NeuroKit2
    amplitudes = amplitudes[np.isfinite(amplitudes)]
    rise_times = rise_times[np.isfinite(rise_times)]

    duration_minutes = len(eda) / fs / 60

    # Power spectral density
    frequencies, psd = welch(
        eda,
        fs=fs,
        nperseg=min(600, len(eda))
    )

    low_band = (frequencies >= 0) & (frequencies <= 0.5)

    features = {
        # SCR features (10)
        "scr_mean": np.mean(phasic),
        "scr_std": np.std(phasic),
        "scr_max": np.max(phasic),
        "scr_min": np.min(phasic),

        "scr_peak_count": peak_count,

        "scr_peak_mean_amp":
            np.mean(amplitudes) if len(amplitudes) else 0,

        "scr_peak_max_amp":
            np.max(amplitudes) if len(amplitudes) else 0,

        "scr_peaks_per_min":
            peak_count / duration_minutes,

        "scr_avg_rise_time":
            np.mean(rise_times) if len(rise_times) else 0,

        "scr_auc":
            trapezoid(np.maximum(phasic, 0), dx=1/fs),

        # SCL features (7)
        "scl_mean": np.mean(tonic),
        "scl_std": np.std(tonic),
        "scl_max": np.max(tonic),
        "scl_min": np.min(tonic),

        "scl_slope":
            np.polyfit(np.arange(len(tonic)), tonic, 1)[0],

        "scl_range": np.ptp(tonic),
        "scl_variation": np.std(np.diff(tonic)),

        # Signal quality features (2)
        "signal_snr": snr_db,
        "movement_ratio": movement_ratio,

        # Spectral features (1)
        "eda_spectral_power_low": np.mean(psd[low_band])
    }

    return features
eda = np.asarray(
    data["signal"]["chest"]["EDA"]
).flatten()
labels = np.asarray(data["label"]).flatten()
sampling_rate = 700
print(eda[-10:])
print(labels[-10:])
lowpass= butter(4,5, btype='lowpass',fs=sampling_rate,output='sos')
highpass= butter(4,0.05,btype='highpass',fs=sampling_rate,output='sos')

lowpassed= sosfiltfilt(lowpass,eda)
highpassed=sosfiltfilt(highpass,lowpassed)
featureRows=[]

downsampledEDA20=resample_poly(highpassed,up=1,down=35)
labels= labels[::35]
components = nk.eda_phasic(
    downsampledEDA20,
    sampling_rate=20,
    method="cvxeda"
)

tonic = components["EDA_Tonic"].to_numpy()
phasic = components["EDA_Phasic"].to_numpy()
peaks, info = nk.eda_peaks(
    phasic,
    sampling_rate=20
)
peakIndicies= np.asarray(info["SCR_Peaks"])
peakAmplitudes= np.asarray(info["SCR_Amplitude"])
riseTimes= np.asarray(info["SCR_RiseTime"])


artifact_mask = detect_artifacts(downsampledEDA20)
featureRows=[]
waveformRows=[]


for windowStart in range(0,len(downsampledEDA20)-WINDOW_SIZE+1,STEP_SIZE):
    windowEnd=windowStart+WINDOW_SIZE
    phasicWindow=phasic[windowStart:windowEnd]
    edaWindow=downsampledEDA20[windowStart:windowEnd]
    tonicWindow=tonic[windowStart:windowEnd]
    labelWindow=labels[windowStart:windowEnd]


    rawStart=windowStart*(SAMPLE_RATE//SAMPLE_FREQUENCY)
    rawEnd=windowEnd*(SAMPLE_RATE//SAMPLE_FREQUENCY)
    snr= calculate_snr(eda[rawStart:rawEnd],lowpassed[rawStart:rawEnd])
    movementRatio=np.mean(artifact_mask[windowStart:windowEnd])
    unique, counts= np.unique(labelWindow,return_counts=True)
    label= unique[np.argmax(counts)]
    purity= np.max(counts)/WINDOW_SIZE
    if purity<0.8:
        continue
    if label not in [1,2]:
        continue



    peakWindowMask= (peakIndicies>=windowStart) & (peakIndicies<windowEnd)



    peakCount=np.sum(peakWindowMask)
    amplitudes=peakAmplitudes[peakWindowMask]
    riseTimesWindow=riseTimes[peakWindowMask]
    features=extract_features(edaWindow,tonicWindow,phasicWindow,amplitudes,riseTimesWindow,peakCount,snr,movementRatio)
    features["subject"] = "S16"
    features["start_time"] = windowStart / SAMPLE_FREQUENCY
    features["label"] = int(label == 2)
    waveformRows.append(edaWindow.copy())
    featureRows.append(features)




df= pd.DataFrame(featureRows)
X_features = df.drop(
    columns=["subject", "start_time", "label"]
).to_numpy()

X_raw = np.asarray(waveformRows)
y = df["label"].to_numpy()
subjects = df["subject"].to_numpy()

np.savez_compressed(
    "/Volumes/TOSHIBA_EXTERNAL_HDD/WESAD/S16/S16_processed.npz",
    X_features=X_features,
    X_raw=X_raw,
    y=y,
    subjects=subjects
)
