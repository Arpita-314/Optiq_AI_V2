"""Three seeded synthetic examples, using the same evaluator."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from .core import Measurement, evaluate, fit, choose_measurement, trace
from .models import reflectance, blur, ring_response

def run(seed=42):
    rng=np.random.default_rng(seed)
    w=np.linspace(450,850,160)
    model=lambda t: reflectance(w,t[0])
    m=Measurement(model([120])+rng.normal(0,.002,w.size),.002)
    film=fit(model,m,[100],([50],[200]))
    if film["covariance_local"] is not None:
        d=film["theta"][0]
        candidates=[]
        for wl in (450,550,650,750,850):
            g=(reflectance([wl],d+.01)-reflectance([wl],d-.01))/.02
            candidates.append((str(wl)+" nm",g,.002,1))
        film["next_measurement"]=choose_measurement(film["covariance_local"],candidates)
    image=np.zeros((64,64)); image[20:25,20:25]=1; image[40:45,38:43]=.7
    observation=blur(image,1.8)+rng.normal(0,.01,image.shape)
    m2=Measurement(observation,.01)
    candidate=np.clip(observation+1.5*(observation-gaussian_filter(observation,1)),0,1)
    vision={"raw":evaluate(m2,blur(observation,1.8)),
            "sharpened":evaluate(m2,blur(candidate,1.8)),
            "ground_truth_rmse":float(np.sqrt(np.mean((candidate-image)**2)))}
    wr=np.linspace(1548,1552,200)
    ring=lambda t:ring_response(wr,*t)
    m3=Measurement(ring([1550.2,.35,.8])+rng.normal(0,.005,wr.size),.005)
    photonics=fit(ring,m3,[1550,.5,.6],([1549,.05,0],[1551,2,1]))
    return trace({"synthetic":True,"seed":seed,"thin_film":film,"imaging":vision,"ring":photonics})

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
