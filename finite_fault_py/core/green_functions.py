# -*- coding: utf-8 -*-
"""
finite_fault_py.core.green_functions
"""
import json, logging, pathlib, subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.special import jv as bessel_j
try:
    from obspy.taup import TauPyModel
    HAS_OBSPY_TAUP = True
except ImportError:
    HAS_OBSPY_TAUP = False
logger = logging.getLogger(__name__)
PI=np.pi; TWOPI=2*PI; DPI=PI/180; EPSILON=1e-4; NLAY=50; NDIS=2000; NT=2049

@dataclass
class VelocityModel:
    layers: np.ndarray
    src_depth: float=0.0; rcv_depth: float=0.0
    _flipped: bool=False; _src_layer: int=0; _rcv_layer: int=0; _n_layers: int=0
    thickness: np.ndarray=field(default_factory=lambda:np.zeros(NLAY))
    vp: np.ndarray=field(default_factory=lambda:np.zeros(NLAY))
    vs: np.ndarray=field(default_factory=lambda:np.zeros(NLAY))
    rho: np.ndarray=field(default_factory=lambda:np.zeros(NLAY))
    qp: np.ndarray=field(default_factory=lambda:np.ones(NLAY)*1e6)
    qs: np.ndarray=field(default_factory=lambda:np.ones(NLAY)*1e6)
    xi: np.ndarray=field(default_factory=lambda:np.zeros(NLAY))
    mu: np.ndarray=field(default_factory=lambda:np.zeros(NLAY))
    hs: float=0.0
    def __post_init__(self): self._build()
    @classmethod
    def from_file(cls,path):
        path=pathlib.Path(path)
        with open(path) as f: lines=f.readlines()
        nl=int(lines[0].strip().split()[0])
        data=np.loadtxt(lines[1:1+nl])
        layers=np.zeros((nl,6))
        layers[:,0]=data[:,3]; layers[:,1]=data[:,0]; layers[:,2]=data[:,1]
        layers[:,3]=data[:,2]; layers[:,4]=data[:,4] if data.shape[1]>4 else 1e6
        layers[:,5]=data[:,5] if data.shape[1]>5 else 1e6
        return cls(layers=layers)
    def _build(self):
        n=self.layers.shape[0]
        thk=self.layers[:,0].copy(); vp=self.layers[:,1].copy(); vs=self.layers[:,2].copy()
        rh=self.layers[:,3].copy(); qp=self.layers[:,4].copy(); qs=self.layers[:,5].copy()
        if thk[-1]>1e-6:
            thk=np.append(thk,0.0); vp=np.append(vp,vp[-1]); vs=np.append(vs,vs[-1])
            rh=np.append(rh,rh[-1]); qp=np.append(qp,qp[-1]); qs=np.append(qs,qs[-1]); n+=1
        cd=np.zeros(n+1)
        for j in range(n):
            cd[j+1]=cd[j]+thk[j]
            if thk[j]<1e-6: cd[j+1]=99999.0
        d1=min(self.src_depth,self.rcv_depth); d2=max(self.src_depth,self.rcv_depth)
        rcv_l=1
        for j in range(n):
            if d1>cd[j] and d1<=cd[j+1]: rcv_l=j+1; break
        if rcv_l>1:
            old=[thk[rcv_l-1:].copy(),vp[rcv_l-1:].copy(),vs[rcv_l-1:].copy(),rh[rcv_l-1:].copy(),qp[rcv_l-1:].copy(),qs[rcv_l-1:].copy()]
            thk[rcv_l-1]=d1-cd[rcv_l-1]; thk=np.append(thk,0.); vp=np.append(vp,0.); vs=np.append(vs,0.)
            rh=np.append(rh,0.); qp=np.append(qp,0.); qs=np.append(qs,0.)
            thk[rcv_l:]=old[0]; vp[rcv_l:]=old[1]; vs[rcv_l:]=old[2]; rh[rcv_l:]=old[3]; qp[rcv_l:]=old[4]; qs[rcv_l:]=old[5]
            thk[rcv_l]=cd[rcv_l]-d1
            if thk[rcv_l]<1e-6: thk[rcv_l]=1e-6
            if thk[rcv_l]>=6371.0: thk[rcv_l]=0.0
            n+=1
        cd=np.zeros(n+1)
        for j in range(n):
            cd[j+1]=cd[j]+thk[j]
            if thk[j]<1e-6: cd[j+1]=99999.0
        src_l=1
        for j in range(n):
            if d2>cd[j] and d2<=cd[j+1]: src_l=j+1; break
        if src_l>1:
            old=[thk[src_l-1:].copy(),vp[src_l-1:].copy(),vs[src_l-1:].copy(),rh[src_l-1:].copy(),qp[src_l-1:].copy(),qs[src_l-1:].copy()]
            thk[src_l-1]=d2-cd[src_l-1]; thk=np.append(thk,0.); vp=np.append(vp,0.); vs=np.append(vs,0.)
            rh=np.append(rh,0.); qp=np.append(qp,0.); qs=np.append(qs,0.)
            thk[src_l:]=old[0]; vp[src_l:]=old[1]; vs[src_l:]=old[2]; rh[src_l:]=old[3]; qp[src_l:]=old[4]; qs[src_l:]=old[5]
            thk[src_l]=cd[src_l]-d2
            if thk[src_l]<1e-6: thk[src_l]=1e-6
            if thk[src_l]>=6371.0: thk[src_l]=0.0
            n+=1
        nl=n
        if self.src_depth<self.rcv_depth: self._flipped=True; rcv_l,src_l=src_l,rcv_l
        self._n_layers=nl; self._src_layer=src_l; self._rcv_layer=rcv_l
        self.thickness[:nl]=thk[:nl]; self.vp[:nl]=vp[:nl]; self.vs[:nl]=vs[:nl]; self.rho[:nl]=rh[:nl]
        self.qp[:nl]=qp[:nl]; self.qs[:nl]=qs[:nl]
        self.vs=np.maximum(self.vs,EPSILON)
        self.vp=np.maximum(self.vp,EPSILON); self.xi=(self.vs/self.vp)**2; self.mu=self.rho*self.vs**2
        self.hs=0.0
        for i in range(nl):
            if i<src_l and i>=rcv_l: self.hs+=self.thickness[i]
        if self.hs<EPSILON: self.hs=self.thickness[src_l-1] if src_l>1 else self.thickness[0]
        if self.hs<EPSILON: self.hs=0.01
    @property
    def n_layers(self): return self._n_layers
    @property
    def src_layer(self): return self._src_layer
    @property
    def rcv_layer(self): return self._rcv_layer

class SourceCoefficients:
    def __init__(self,stype=2,xi=0.25,mu=1.0,flip=1):
        self.stype=stype; self.si=np.zeros((3,6),dtype=complex)
        if stype==2:
            self.si[0,1]=2.0*xi/mu; self.si[0,3]=4.0*xi-3.0
            self.si[1,0]=flip/mu; self.si[1,4]=-self.si[1,0]; self.si[2,3]=1.0; self.si[2,5]=-1.0
        elif stype==0: self.si[0,1]=xi/mu; self.si[0,3]=2.0*xi
        elif stype==1: self.si[0,2]=-flip; self.si[1,3]=-1.0; self.si[1,5]=1.0
        else: raise ValueError(f"Unknown source type: {stype}")
    def separate(self,updn=0,ra=1,rb=1,r_=1,r1=1,mu2=1):
        ss=self.si.copy()
        if updn==0: return ss
        ii=self.stype+1; ra1=1.0/ra; rb1=1.0/rb; dum=updn*r_
        temp=np.zeros((4,4),dtype=complex)
        temp[0,0]=1.0; temp[0,1]=dum*(rb-r1*ra1); temp[0,2]=0.0; temp[0,3]=dum*(ra1-rb)/mu2
        temp[1,0]=dum*(ra-r1*rb1); temp[1,1]=1.0; temp[1,2]=dum*(rb1-ra)/mu2; temp[1,3]=0.0
        temp[2,0]=0.0; temp[2,1]=dum*(rb-r1*r1*ra1)*mu2; temp[2,2]=1.0; temp[2,3]=dum*(r1*ra1-rb)
        temp[3,0]=dum*(ra-r1*r1*rb1)*mu2; temp[3,1]=0.0; temp[3,2]=dum*(r1*rb1-ra); temp[3,3]=1.0
        tsh=(updn*2.0/mu2)*rb1
        for i in range(ii):
            ss[i,:4]=temp@self.si[i,:4]/2.0
            ss[i,4]=(self.si[i,4]+tsh*self.si[i,5])/2.0
            ss[i,5]=(self.si[i,5]+self.si[i,4]/tsh)/2.0
        return ss

class HaskellPropagator:
    @staticmethod
    def layer_param(k,thick,vp,vs,mu):
        k2=k*k; ka=(1.0/(vp*vp))/k2; kb=(1.0/(vs*vs))/k2
        r=2.0/kb; kd=k*thick; mu2=2.0*mu
        ra=np.sqrt(1.0-ka+0j); rb=np.sqrt(1.0-kb+0j); r1=1.0-1.0/r
        return dict(kd=kd,mu2=mu2,ra=ra,rb=rb,r=r,r1=r1)
    @staticmethod
    def sh_ch(a,kd):
        y=kd*a; r=y.real; i=y.imag; ex=np.exp(-r)
        yc=0.5*np.exp(1j*i); xc=ex*ex*np.conj(yc)
        c=yc+xc; x=(yc-xc)*a; y=(yc-xc)/a
        return c,y,x,ex
    @classmethod
    def compound_matrix(cls,lp):
        kd,mu2,ra,rb,r,r1=(lp[k] for k in ('kd','mu2','ra','rb','r','r1'))
        Ca,Ya,Xa,exa=cls.sh_ch(ra,kd); Cb,Yb,Xb,exb=cls.sh_ch(rb,kd)
        CaCb=Ca*Cb; CaYb=Ca*Yb; CaXb=Ca*Xb; XaCb=Xa*Cb; XaXb=Xa*Xb; YaCb=Ya*Cb; YaYb=Ya*Yb
        ex=exa*exb; r2=r*r; r3=r1*r1
        a=np.zeros((7,7),dtype=complex)
        a[0,0]=((1.0+r3)*CaCb-XaXb-r3*YaYb-2.0*r1*ex)*r2
        a[0,1]=(XaCb-CaYb)*r/mu2
        a[0,2]=((1.0+r1)*(CaCb-ex)-XaXb-r1*YaYb)*r2/mu2
        a[0,3]=(YaCb-CaXb)*r/mu2
        a[0,4]=(2.0*(CaCb-ex)-XaXb-YaYb)*r2/(mu2*mu2)
        a[1,0]=(r3*YaCb-CaXb)*r*mu2; a[1,1]=CaCb; a[1,2]=(r1*YaCb-CaXb)*r; a[1,3]=-Ya*Xb; a[1,4]=a[0,3]
        a[2,0]=2.0*mu2*r2*(r1*r3*YaYb-(CaCb-ex)*(r3+r1)+XaXb)
        a[2,1]=2.0*r*(r1*CaYb-XaCb); a[2,2]=2.0*(CaCb-a[0,0])+ex; a[2,3]=-2.0*a[1,2]; a[2,4]=-2.0*a[0,2]
        a[3,0]=mu2*r*(XaCb-r3*CaYb); a[3,1]=-Xa*Yb; a[3,2]=-a[2,1]/2.0; a[3,3]=a[1,1]; a[3,4]=a[0,1]
        a[4,0]=mu2*mu2*r2*(2.0*(CaCb-ex)*r3-XaXb-r3*r3*YaYb)
        a[4,1]=a[3,0]; a[4,2]=-a[2,0]/2.0; a[4,3]=a[1,0]; a[4,4]=a[0,0]
        a[5,5]=Cb; a[5,6]=-2.0*Yb/mu2; a[6,5]=-mu2*Xb/2.0; a[6,6]=Cb
        return a
    @staticmethod
    def e_vector(ra,rb,r1,mu2):
        e=np.zeros(7,dtype=complex); e[0]=ra*rb-1.0; e[1]=mu2*rb*(1.0-r1)
        e[2]=mu2*(r1-ra*rb); e[3]=mu2*ra*(r1-1.0); e[4]=mu2*mu2*(ra*rb-r1*r1); e[5]=-1.0; e[6]=mu2*rb/2.0
        return e
    @staticmethod
    def initial_g(r,ra,rb,r1,mu2):
        g=np.zeros(7,dtype=complex); delta=r*(1.0-ra*rb)-1.0
        g[0]=mu2*(delta-r1); g[1]=ra; g[2]=delta; g[3]=-rb; g[4]=(1.0+delta)/mu2; g[5]=-1.0; g[6]=2.0/(rb*mu2)
        return g
    @staticmethod
    def init_beg():
        b=np.eye(7,dtype=complex); e=np.zeros(7,complex); g=np.zeros(7,complex)
        e[0]=1.0; e[5]=1.0; g[4]=1.0; g[6]=1.0
        return b,e,g
    @staticmethod
    def propagate_g(a,g):
        t=np.zeros(7,complex)
        for i in range(5): t[i]=np.dot(g[:5],a[:5,i])
        for i in range(5,7): t[i]=g[5]*a[5,i]+g[6]*a[6,i]
        return t
    @staticmethod
    def initial_z(s,g):
        z=np.zeros((3,5),dtype=complex)
        for i in range(3):
            z[i,0]=-s[i,1]*g[0]-s[i,2]*g[1]+s[i,3]*g[2]
            z[i,1]= s[i,0]*g[0]-s[i,2]*g[2]-s[i,3]*g[3]
            z[i,2]= s[i,0]*g[1]+s[i,1]*g[2]-s[i,3]*g[4]
            z[i,3]=-s[i,0]*g[2]+s[i,1]*g[3]+s[i,2]*g[4]
            z[i,4]= s[i,4]*g[5]+s[i,5]*g[6]
        return z
    @staticmethod
    def propagate_z(a,z):
        for i in range(3): z[i,:4]=z[i,:4]@a[:4,:4]; z[i,4]*=a[4,4]
        return z
    @staticmethod
    def propagate_b(c,b):
        t=np.zeros((7,7),complex); t[:5,:5]=b[:5,:5]@c[:5,:5]
        for i in range(5,7):
            for j in range(5,7): t[i,j]=b[i,5]*c[5,j]+b[i,6]*c[6,j]
        b[:]=t; return b

def _haskell_matrix_5x5(lp):
    mu2,r,r1,kd,ra,rb=(lp[k] for k in ('mu2','r','r1','kd','ra','rb'))
    Ca,Ya,Xa,exa=HaskellPropagator.sh_ch(ra,kd); Cb,Yb,Xb,exb=HaskellPropagator.sh_ch(rb,kd)
    Ca2=Ca*exb; Xa2=Xa*exb; Ya2=Ya*exb; Cb2=Cb*exa; Yb2=Yb*exa; Xb2=Xb*exa
    a=np.zeros((5,5),dtype=complex)
    a[0,0]=r*(Ca2-r1*Cb2); a[0,1]=r*(r1*Ya2-Xb2); a[0,2]=(Cb2-Ca2)*r/mu2; a[0,3]=(Xb2-Ya2)*r/mu2
    a[1,0]=r*(r1*Yb2-Xa2); a[1,1]=r*(Cb2-r1*Ca2); a[1,2]=(Xa2-Yb2)*r/mu2; a[1,3]=-a[0,2]
    a[2,0]=mu2*r*r1*(Ca2-Cb2); a[2,1]=mu2*r*(r1*r1*Ya2-Xb2); a[2,2]=a[1,1]; a[2,3]=-a[0,1]
    a[3,0]=mu2*r*(r1*r1*Yb2-Xa2); a[3,1]=-a[2,0]; a[3,2]=-a[1,0]; a[3,3]=a[0,0]
    a[4,4]=exb
    return a

def dynamic_kernel(k,omega,model,source):
    hp=HaskellPropagator; nl=model.n_layers; b,e,g=hp.init_beg(); z=np.zeros((3,5),complex)
    att=np.log(omega/TWOPI+0j)/PI+0.5j
    ka=np.zeros(NLAY,complex); kb=np.zeros(NLAY,complex)
    for i in range(nl):
        ka[i]=omega/(model.vp[i]*(1.0+att/model.qp[i])); kb[i]=omega/(model.vs[i]*(1.0+att/model.qs[i]))
        ka[i]*=ka[i]; kb[i]*=kb[i]
    for j in range(nl-1,-1,-1):
        lp=hp.layer_param(k,model.thickness[j],model.vp[j],model.vs[j],model.mu[j])
        if j==nl-1 and model.thickness[j]<EPSILON:
            g[:]=hp.initial_g(lp['r'],lp['ra'],lp['rb'],lp['r1'],lp['mu2'])
        elif j==0 and model.thickness[0]<EPSILON:
            e[:]=hp.e_vector(lp['ra'],lp['rb'],lp['r1'],lp['mu2']); break
        else:
            c=hp.compound_matrix(lp); g[:]=hp.propagate_g(c,g)
        if j==model.src_layer:
            ss=source.separate(updn=0,ra=lp['ra'],rb=lp['rb'],r_=lp['r'],r1=lp['r1'],mu2=lp['mu2'])
            z=hp.initial_z(ss,g)
        if j<model.src_layer:
            if j>=model.rcv_layer:
                a=_haskell_matrix_5x5(lp); z=hp.propagate_z(a,z)
            else:
                c=hp.compound_matrix(lp); b=hp.propagate_b(c,b)
    e[2]*=2.0; rayl=np.dot(g[:5],e[:5]); love=g[5]*e[5]+g[6]*e[6]
    for i in range(4): g[i]=np.dot(b[i,:5],e[:5])
    g[2]/=2.0; g[5]=b[5,5]*e[5]+b[5,6]*e[6]
    for i in range(3):
        dum=z[i,1]*g[0]+z[i,2]*g[1]-z[i,3]*g[2]
        z[i,1]=-z[i,0]*g[0]+z[i,2]*g[2]+z[i,3]*g[3]; z[i,0]=dum; z[i,4]*=g[5]
    u=np.zeros((3,3),complex); dum=k if source.stype!=1 else 1.0
    for i in range(3): u[i,0]=dum*z[i,1]/rayl; u[i,1]=dum*z[i,0]/rayl; u[i,2]=dum*z[i,4]/love
    return u

def static_kernel(k,model,source):
    hp=HaskellPropagator; nl=model.n_layers; b,e,g=hp.init_beg(); z=np.zeros((3,5),complex)
    for j in range(nl-1,-1,-1):
        lp=hp.layer_param(k,model.thickness[j],model.vp[j],model.vs[j],model.mu[j])
        if j==nl-1 and model.thickness[j]<EPSILON:
            g[:]=hp.initial_g(lp['r'],lp['ra'],lp['rb'],lp['r1'],lp['mu2'])
        elif j==0 and model.thickness[0]<EPSILON:
            e[:]=hp.e_vector(lp['ra'],lp['rb'],lp['r1'],lp['mu2']); break
        else:
            c=hp.compound_matrix(lp); g[:]=hp.propagate_g(c,g)
        if j==model.src_layer:
            ss=source.separate(updn=0,ra=lp['ra'],rb=lp['rb'],r_=lp['r'],r1=lp['r1'],mu2=lp['mu2'])
            z=hp.initial_z(ss,g)
        if j<model.src_layer:
            if j>=model.rcv_layer: a=_haskell_matrix_5x5(lp); z=hp.propagate_z(a,z)
            else: c=hp.compound_matrix(lp); b=hp.propagate_b(c,b)
    e[2]*=2.0; rayl=np.dot(g[:5],e[:5]); love=g[5]*e[5]+g[6]*e[6]
    for i in range(4): g[i]=np.dot(b[i,:5],e[:5])
    g[2]/=2.0; g[5]=b[5,5]*e[5]+b[5,6]*e[6]
    for i in range(3):
        dum=z[i,1]*g[0]+z[i,2]*g[1]-z[i,3]*g[2]
        z[i,1]=-z[i,0]*g[0]+z[i,2]*g[2]+z[i,3]*g[3]; z[i,0]=dum; z[i,4]*=g[5]
    u=np.zeros((3,3),complex)
    for i in range(3): u[i,0]=k*z[i,1]/rayl; u[i,1]=k*z[i,0]/rayl; u[i,2]=k*z[i,4]/love
    return u

@dataclass
class FKConfig:
    dt: float=0.1; nfft: int=512; sigma: float=2.0; taper: float=0.2
    pmin: float=0.0; pmax: float=1.11; dk_factor: float=0.2; kc: float=30.0
    smth: int=1; wc1: int=1; wc2: int=1

def fk_compute(distances,model,source,config,t0=None,dynamic=True):
    nx=len(distances); nfft=config.nfft; nfft2=nfft//2
    dt=config.dt/config.smth; nfft_act=config.smth*nfft; nfft3=nfft_act//2
    dw=TWOPI/(nfft*dt); sigma=config.sigma*dw/TWOPI
    wc=int(nfft2*(1.0-config.taper)); wc=max(wc,1); tpr=PI/(nfft2-wc+1)
    wc2=min(config.wc2,wc); wc1=min(config.wc1,wc2)
    vs_rcv=model.vs[model.rcv_layer]; hs=max(model.hs,0.01)
    dk=config.dk_factor*PI/max(np.max(distances),hs); dk=min(dk,0.03)
    kc=config.kc/hs; const=dk/TWOPI
    n_com=3+3*source.stype; summ=np.zeros((9,nx,nfft2),dtype=complex)
    for j in range(wc1,nfft2):
        omega_val=(j-1)*dw; w=complex(omega_val,-sigma); att=np.log(w/TWOPI)/PI+0.5j
        k=omega_val*config.pmin/vs_rcv+0.5*dk
        kmax=(np.sqrt(kc+(config.pmax*omega_val/vs_rcv)**2)-k)/dk
        nk=max(int(round(kmax.real if hasattr(kmax,'real') else kmax)),1)
        for ik in range(nk):
            kl=k+ik*dk; u=dynamic_kernel(kl,w,model,source)
            fs=-1.0 if model._flipped else 1.0
            for ix in range(nx):
                z=kl*distances[ix]
                if z<0.5:
                    z2=z*z; aj0=1.0-z2/4.0+z2*z2/64.0
                    aj1=z/2.0*(1.0-z2/8.0+z2*z2/192.0)
                    aj2=z2/8.0*(1.0-z2/12.0+z2*z2/384.0)
                else: aj0=bessel_j(0,z); aj1=bessel_j(1,z); aj2=bessel_j(2,z)
                summ[0,ix,j]+=u[0,0]*aj0*fs; summ[1,ix,j]+=-u[1,0]*aj1; summ[2,ix,j]+=-u[2,0]*aj1
                if z>1e-10: nf1=(u[1,1]+u[2,1])*aj1/z
                else: nf1=(u[1,1]+u[2,1])/2.0
                summ[3,ix,j]+=u[0,1]*aj1*fs; summ[4,ix,j]+=u[1,1]*aj0-nf1; summ[5,ix,j]+=u[2,1]*aj0-nf1
                if z>1e-10: nf2=2.0*(u[1,2]+u[2,2])*aj2/z
                else: nf2=2.0*(u[1,2]+u[2,2])*z/8.0
                summ[6,ix,j]+=u[0,2]*aj2*fs; summ[7,ix,j]+=u[1,2]*aj1-nf2; summ[8,ix,j]+=u[2,2]*aj1-nf2
        filt=const
        if dynamic and j>wc: filt=0.5*(1.0+np.cos((j-wc)*tpr))*filt
        if dynamic and j<wc2: filt=0.5*(1.0+np.cos((wc2-j)*PI/(wc2-wc1)))*filt
        t0a=t0 if t0 is not None else np.zeros(nx)
        for ix in range(nx):
            atf=filt*np.exp(1j*omega_val*t0a[ix])
            for l in range(n_com): summ[l,ix,j]*=atf
    green=np.zeros((nfft_act,8,nx)); new_old=[8,5,7,4,1,6,3,0]
    dfac=np.exp(sigma*dt); t0a=t0 if t0 is not None else np.zeros(nx)
    if nfft2==1 or not dynamic:
        for ix in range(nx):
            for l in range(8): green[0,l,ix]=summ[new_old[l],ix,0].real
    else:
        for ix in range(nx):
            z2i=np.exp(sigma*t0a[ix])
            for l in range(8):
                data1=np.zeros(nfft3,complex); data1[:nfft2]=summ[new_old[l],ix,:nfft2]
                td=np.fft.irfft(data1,n=nfft_act*2)[:nfft_act*2]; green[0,l,ix]=0.0; z2=z2i
                for jt in range(1,nfft_act):
                    if 2*jt<len(td): green[jt,l,ix]=td[2*jt-2].real*z2; z2*=dfac
    return green

def compute_travel_times(distances,model,phase_list=None):
    if not HAS_OBSPY_TAUP:
        return distances/max(model.vp[0],0.1), distances/max(model.vs[0],0.1)
    if phase_list is None: phase_list=['P','S','p','s']
    layers=[]
    for i in range(model.n_layers-1):
        if model.thickness[i]>=1e-6: layers.append((model.thickness[i],model.vp[i],model.vs[i],model.rho[i]))
    layers.append((0.0,model.vp[model.n_layers-1],model.vs[model.n_layers-1],model.rho[model.n_layers-1]))
    import tempfile,os
    with tempfile.NamedTemporaryFile(mode='w',suffix='.tvel',delete=False) as tf:
        tf.write('# custom model\\n')
        for L in layers: tf.write(f'{L[0]:.4f} {L[1]:.4f} {L[2]:.4f} {L[3]:.4f}\\n')
        tpath=tf.name
    try:
        tpm=TauPyModel.from_file(tpath); tp=np.zeros(len(distances)); ts=np.zeros(len(distances))
    finally: os.unlink(tpath)
    for i,dist in enumerate(distances):
        arrs=tpm.get_travel_times(source_depth_in_km=model.src_depth,distance_in_degree=dist/111.19,phase_list=phase_list)
        pt=1e10; st=1e10
        for arr in arrs:
            if arr.name.upper().startswith('P') or arr.name=='p': pt=min(pt,arr.time)
            if arr.name.upper().startswith('S') or arr.name=='s': st=min(st,arr.time)
        tp[i]=pt if pt<1e9 else dist/max(model.vp[0],0.1)
        ts[i]=st if st<1e9 else dist/max(model.vs[0],0.1)
    return tp,ts

def radiation_dc(strike,dip,rake,azimuth,takeoff_angle=90.0):
    dr=np.deg2rad(dip); saz=np.deg2rad(azimuth-strike)
    sd=np.sin(dr); cd=np.cos(dr); s2d=np.sin(2*dr); c2d=np.cos(2*dr)
    sa=np.sin(saz); ca=np.cos(saz); s2a=np.sin(2*saz); c2a=np.cos(2*saz)
    cv=np.zeros((2,3)); cv[0,0]=-0.5*s2d*c2a; cv[0,1]=-sa*c2d; cv[0,2]=0.5*s2d
    cv[1,0]=-sd*s2a; cv[1,1]=ca*cd; cv[1,2]=0.0
    cr=np.zeros((2,5)); cr[0,0]=-0.5*s2d*c2a; cr[0,1]=-sa*c2d; cr[0,2]=0.5*s2d
    cr[1,0]=-0.5*s2d*s2a; cr[1,1]=ca*c2d; cr[1,2]=0.0
    return cv,cr

def radiation_sf(azimuth,strike,dip):
    c=PI/180.0; sstk=(azimuth-strike)*c; ddip=dip*c
    return np.array([-np.sin(ddip),np.cos(ddip)*np.sin(sstk),np.cos(ddip)*np.cos(sstk)])

@dataclass
class GreenBankConfig:
    dist_min: float=0.0; dist_max: float=600.0; d_step: float=1.0
    dep_min: float=1.0; dep_max: float=100.0; dep_step: float=2.0
    lnpt: int=9; dt: float=0.1; t_cor: float=10.0
    vel_model: str="vel_model.txt"; gf_bank: str="green_bank.npz"

class GreenFunctionBank:
    def __init__(self,config): self.config=config; self._data=None; self._model=None
    @property
    def n_dist(self): return int((self.config.dist_max-self.config.dist_min)/self.config.d_step)+1
    @property
    def n_depth(self): return int((self.config.dep_max-self.config.dep_min)/self.config.dep_step)+1
    @property
    def distances(self): return np.arange(self.n_dist)*self.config.d_step+self.config.dist_min
    @property
    def depths(self): return np.arange(self.n_depth)*self.config.dep_step+self.config.dep_min
    @property
    def nfft(self): return 2**self.config.lnpt
    def compute_bank(self,vel_model_path,data_type="strong",max_depth=None):
        model=VelocityModel.from_file(vel_model_path); self._model=model
        depths=self.depths
        if max_depth is not None: depths=np.arange(int((max_depth-self.config.dep_min)/self.config.dep_step)+1)*self.config.dep_step+self.config.dep_min
        nd=len(depths); nfft=self.nfft; disp=data_type in ("cgnss",)
        gd=np.zeros((nd,self.n_dist,nfft,8),dtype=np.float32); td=np.zeros((nd,self.n_dist),dtype=np.float32)
        fkc=FKConfig(dt=self.config.dt,nfft=nfft)
        for iz,depth in enumerate(depths):
            mi=VelocityModel(layers=model.layers,src_depth=depth,rcv_depth=0.0)
            tp,ts=compute_travel_times(self.distances,mi); t0=np.minimum(tp,ts)-self.config.t_cor; t0=np.maximum(t0,-50.0)
            td[iz,:]=t0; sl=mi.src_layer
            src=SourceCoefficients(stype=2,xi=mi.xi[sl],mu=mi.mu[sl],flip=-1 if mi._flipped else 1)
            green=fk_compute(self.distances,mi,src,fkc,t0=t0,dynamic=not disp)
            gd[iz,:,:,:]=green[:nfft,:,:].transpose(1,2,0)
            logger.info(f"Depth {depth:.1f} km ({iz+1}/{nd}) done")
        self._data={'green':gd,'t0':td,'distances':self.distances,'depths':depths,'dt':self.config.dt,'nfft':nfft}
    def save(self,path=None):
        if self._data is None: raise RuntimeError("No data"); np.savez_compressed(pathlib.Path(path or self.config.gf_bank),**self._data)
    def load(self,path=None): self._data=dict(np.load(pathlib.Path(path or self.config.gf_bank)))
    def get_green(self,distance,depth):
        if self._data is None: raise RuntimeError("Bank not loaded")
        ix=np.argmin(np.abs(self._data['distances']-distance)); iz=np.argmin(np.abs(self._data['depths']-depth))
        return self._data['green'][iz,ix]

def gf_retrieve(used_data_type,default_dirs,directory=pathlib.Path()):
    directory=pathlib.Path(directory)
    for dtype in used_data_type:
        logger.info(f"Computing {dtype} GFs")
        try: _compute_with_bank(directory,dtype,default_dirs)
        except Exception as e:
            logger.warning(f"Python-native {dtype} GF failed: {e}. Trying Fortran.")
            _run_fortran_fallback(dtype,directory,default_dirs)

def _compute_with_bank(directory,dtype,default_dirs):
    directory=pathlib.Path(directory); vm=directory/"vel_model.txt"
    if not vm.exists(): raise FileNotFoundError(str(vm))
    cfg=GreenBankConfig()
    if dtype=="cgnss": cfg.t_cor=25.0
    bank=GreenFunctionBank(cfg); bank.compute_bank(vm,data_type="cgnss" if dtype=="cgnss" else dtype)
    bank.save(directory/f"green_bank_{dtype}.npz")

def _run_fortran_fallback(dtype,directory,default_dirs):
    bm={"body":"tele_gf","surf":"tele_gf","strong":"strong_motion_gf","cgnss":"strong_motion_gf","gnss":"gnss_gf","imagery":"gnss_gf"}
    am={"strong":"str","cgnss":"cgnss","gnss":"gnss","imagery":"imagery"}
    binary=default_dirs.get(bm.get(dtype,""))
    if binary and pathlib.Path(binary).exists():
        args=[binary]
        if dtype in am: args.append(am[dtype])
        args.append(f"{directory}/"); subprocess.run(args,check=False)

def fk_green_fun1(data_prop,tensor_info,location,cgnss=False,max_depth=None,directory=pathlib.Path()):
    directory=pathlib.Path(directory); sampling=data_prop["sampling"]
    dt=sampling["dt_strong"] if not cgnss else sampling["dt_cgnss"]
    depth=tensor_info["depth"]; ts=tensor_info["time_shift"]
    md=max(1,depth-100)
    if max_depth is None: max_depth=max(30,2*depth); max_depth=min(max_depth,depth+60)
    max_depth=max_depth+5; md2=0; md3=600 if ts<40 else 1000; tc=10 if not cgnss else 25
    gd={"location":str(location),"min_depth":md,"max_depth":max_depth,"min_dist":md2,"max_dist":md3,"dt":dt,"time_corr":tc}
    name="strong_motion_gf.json" if not cgnss else "cgnss_gf.json"
    with open(directory/name,"w") as f: json.dump(gd,f,sort_keys=True,indent=4,separators=(",",": "),ensure_ascii=False)
    return gd

def distaz(lat1,lon1,lat2,lon2):
    try:
        from obspy.geodetics import gps2dist_azimuth
        dm,az,baz=gps2dist_azimuth(lat1,lon1,lat2,lon2); return dm/1000.0,az,baz
    except ImportError:
        R=6371.0; dlat=np.deg2rad(lat2-lat1); dlon=np.deg2rad(lon2-lon1)
        a=np.sin(dlat/2)**2+np.cos(np.deg2rad(lat1))*np.cos(np.deg2rad(lat2))*np.sin(dlon/2)**2
        c=2*np.arctan2(np.sqrt(a),np.sqrt(1-a)); dist=R*c
        az=np.rad2deg(np.arctan2(np.sin(dlon)*np.cos(np.deg2rad(lat2)),np.cos(np.deg2rad(lat1))*np.sin(np.deg2rad(lat2))-np.sin(np.deg2rad(lat1))*np.cos(np.deg2rad(lat2))*np.cos(dlon)))
        return dist,az%360,(az+180)%360

def compute_static_gf_subfaults(directory,data_type="gnss"):
    directory=pathlib.Path(directory)
    sf=directory/("static_data.txt" if data_type=="gnss" else "imagery_data.txt")
    of=directory/("Green_static_subfault.txt" if data_type=="gnss" else "Insar_static_subfault.txt")
    with open(sf) as f:
        ns=int(f.readline().strip().split()[0]); f.readline()
        stations=[dict(name=p[1],lat=float(p[2]),lon=float(p[3])) for p in (f.readline().strip().split() for _ in range(ns))]
    ff=directory/"fault&rise_time.txt"
    with open(ff) as f:
        nxs0,nys0,cdepth=map(float,f.readline().strip().split()[:3])
        n_seg,dxs,dys,nxp,nyp=map(float,f.readline().strip().split()[:5]); n_seg,nxp,nyp=int(n_seg),int(nxp),int(nyp)
        f.readline()
        segments=[]
        for _ in range(n_seg):
            io_seg,dip_s,stk_s=map(float,f.readline().strip().split()[:3])
            nxs_s,nys_s=map(int,f.readline().strip().split()[:2]); segments.append(dict(dip=dip_s,strike=stk_s,nxs=nxs_s,nys=nys_s))
            for __ in range(nys_s*nxs_s): f.readline()
    psf=directory/"point_sources.txt"; pss=[]
    with open(psf) as f:
        for _ in range(n_seg):
            f.readline(); seg_ps=[]
            for __ in range(segments[_]['nys']):
                row_ps=[]
                for ___ in range(segments[_]['nxs']):
                    col_ps=[]
                    for ____ in range(nyp):
                        r2=[]
                        for _____ in range(nxp): r2.append(list(map(float,f.readline().strip().split())))
                        col_ps.append(r2)
                    row_ps.append(col_ps)
                seg_ps.append(row_ps)
            pss.append(seg_ps)
    bm=VelocityModel.from_file(directory/"vel_model.txt"); area=dxs*dys; fkc=FKConfig(dt=1.0,nfft=1)
    with open(of,'w') as out:
        out.write(f"{ns}\n")
        for ir,sta in enumerate(stations):
            logger.info(f"Static GF: {sta['name']} ({ir+1}/{ns})"); out.write(f"{ir+1}\n")
            for i_seg,seg in enumerate(segments):
                out.write(f"{i_seg+1}\n"); dip=seg['dip']; theta=seg['strike']
                for iys in range(seg['nys']):
                    gd=np.zeros((3,seg['nxs'])); gs=np.zeros((3,seg['nxs']))
                    for iyp in range(nyp):
                        dp=pss[i_seg][iys][0][iyp][0][2]; mi=VelocityModel(layers=bm.layers,src_depth=dp,rcv_depth=0.0)
                        sl=mi.src_layer; niu=mi.vs[sl]**2*mi.rho[sl]
                        np_pts=seg['nxs']*nxp; dists=np.zeros(np_pts); azis=np.zeros(np_pts); angs=np.zeros(np_pts); ll=0
                        for ixs in range(seg['nxs']):
                            for ixp in range(nxp):
                                lat_p=pss[i_seg][iys][ixs][iyp][ixp][0]; lon_p=pss[i_seg][iys][ixs][iyp][ixp][1]
                                dis,az,baz=distaz(sta['lat'],sta['lon'],lat_p,lon_p)
                                dists[ll]=max(0.25,dis); azis[ll]=az; angs[ll]=np.deg2rad(baz-180.0); ll+=1
                        t0=-50.0*np.ones(ll); src=SourceCoefficients(stype=2,xi=mi.xi[sl],mu=mi.mu[sl],flip=-1 if mi._flipped else 1)
                        gp=fk_compute(dists,mi,src,fkc,t0=t0,dynamic=False); ll=0
                        for ixs in range(seg['nxs']):
                            for ixp in range(nxp):
                                cv,cr=radiation_dc(theta,dip,90.0,azis[ll],90.0)
                                gd[0,ixs]+=sum(cv[0,j]*gp[0,j+5,ll] for j in range(3))*niu*area
                                gs[0,ixs]+=sum(cv[1,j]*gp[0,j+5,ll] for j in range(3))*niu*area
                                for j in range(3):
                                    gd[1,ixs]+=cr[0,j]*gp[0,j,ll]*niu*area; gs[1,ixs]+=cr[1,j]*gp[0,j,ll]*niu*area
                                    gd[2,ixs]+=cr[0,j]*gp[0,j,ll]*niu*area; gs[2,ixs]+=cr[1,j]*gp[0,j,ll]*niu*area
                                ll+=1
                    for ixs in range(seg['nxs']):
                        gd2=gd[:,ixs]/(nxp*nyp); gs2=gs[:,ixs]/(nxp*nyp)
                        out.write(f"{gd2[0]:.6e} {gs2[0]:.6e} {gd2[1]:.6e} {gs2[1]:.6e} {gd2[2]:.6e} {gs2[2]:.6e}\n")
    logger.info(f"Static GF written to {of}")
