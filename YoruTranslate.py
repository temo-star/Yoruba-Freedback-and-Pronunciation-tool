

import librosa
import numpy
from scipy.signal import convolve2d
import numpy as np

MY_VOICE_FILE = r"C:\Users\oriol\Downloads\Vocaroo 31 Dec 2026 15_40_55 GMT 1nYhyb8aOtvb.mp3"


file = r"C:\Users\oriol\Downloads\arm.mp3"
file, sr = librosa.load(file, sr=None)
specto = librosa.stft(file)
ARM = numpy.abs(specto)















voicefile = r"C:\Users\oriol\Downloads\scar.mp3" 
voicefile, sr = librosa.load(voicefile, sr=None)
specto = librosa.stft(file)
MY_VOICE = numpy.abs(specto)







myvoice, sr = librosa.load(
MY_VOICE_FILE, sr=None) 

f0, voice, probability = librosa.pyin(
     myvoice ,
     fmin=librosa.note_to_hz("C2"),
     fmax=librosa.note_to_hz("C7"),
     sr=sr
)

times = librosa.times_like(f0, sr=sr)
                                       
                                       
armfile = r"C:\Users\oriol\Downloads\arm.mp3"                                     
arm = numpy.abs(specto)                                      


spectral_centroids = librosa.feature.spectral_centroid(y=myvoice, sr=sr)[0]  

arm_audio, sr = librosa.load(armfile, sr = 22050)
voice_audio, _ =  librosa.load(
MY_VOICE_FILE , sr=22050)

mean_centroid = np.mean(spectral_centroids)

def z_score_normalize(curve):
     mean = np.mean(curve)
     std = np.std(curve)
     if std == 0:
        return np.zero_like(curve)
     return (curve - mean)/std


voiceenergy = librosa.feature.rms(y=voice_audio)[0]
def min_max(values):
     
     minmax = []
     
     loudest = np.max(values)
     for i in range(0, len(values)):
          val = values[i] / loudest
          minmax.append(val)
     return minmax

test = min_max(voiceenergy)

armenergy = librosa.feature.rms(y=arm_audio)[0]
voiceenergy = librosa.feature.rms(y=voice_audio)[0]
def min_max(values):
     
     minmax = []
     
     loudest = np.max(values)
     for i in range(0, len(values)):
          val = values[i] / loudest
          minmax.append(val)
     return minmax

test = min_max(armenergy)

cost_matrix = np.abs(armenergy[:, None] - voiceenergy )




def findsp(cost):
     rows, cols = len(cost_matrix), len(cost_matrix[0])
     sp = [(0,0)] * cols
     sp[0] = (cost_matrix[0][0], 0)

     for j in range(1, cols):
          prev_cost, prev_steps = sp[j-1]
          sp[j] = (prev_cost + cost_matrix[0][j], prev_steps + 1)
     for i in range (1, rows):
          prev_diag = sp[0]
          sp[0] = (sp[0][0] + cost_matrix[1][0], sp[0][1] + 1)

          for j in range(1,cols):
               temp = sp[j]
               best_cost, best_steps = min(sp[j], sp[j-1], prev_diag)
               sp[j] = (best_cost + cost_matrix[i][j], best_steps + 1)
               prev_diag = temp

     final_cost, total_steps = sp[-1]
     avg_cost = final_cost/total_steps 
     return( final_cost, total_steps, avg_cost)

final_cost, steps, result = findsp(cost_matrix)



if result < 0.017:
    print ("Perfect pronunciation!")
elif result < 0.022705384 and result > 0.017 :
     print(" Try and start on a lower tone and rising on the pa syllable. It sounds like you are saying scar which is a sharper jump in tone try a more gentle mid - high rise")
elif result > 0.022705384:
    print("Try and sound out the letters more clearly a - p -a it sounds like a different word!")
else:
     pass