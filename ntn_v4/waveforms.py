"""Waveform synthesis and analysis on explicit guarded sample windows."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag


def dft(n):
    return np.exp(-2j*np.pi*np.outer(np.arange(n),np.arange(n))/n)/np.sqrt(n)


def haar(n, rng):
    z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    q,r=np.linalg.qr(z)
    diagonal=np.diag(r)
    return q*(diagonal/abs(diagonal))


def afdm_parameters(fft,max_doppler_index,max_delay_samples=None,fractional_guard=0):
    """Bemani et al. (47)–(48), with a conservative outward rounding."""
    alpha=int(np.ceil(abs(max_doppler_index)))
    span=alpha+fractional_guard
    separated = (2*span+(2*span+1)*max_delay_samples<fft
                 if max_delay_samples is not None else None)
    return (2*span+1)/(2*fft), np.sqrt(2)/(10*fft), separated


def afdm_block(fft,cp,active,c1,c2):
    """Inverse DAFT with Eq. (21) evaluated directly at negative sample times."""
    time=np.arange(-cp,fft)
    bins=np.asarray(active)%fft
    angle=c1*time[:,None]**2+time[:,None]*bins/fft+c2*bins**2
    return np.exp(2j*np.pi*angle)/np.sqrt(fft+cp)


def ofdm_block(fft,cp,active):
    return afdm_block(fft,cp,active,0,0)


def otfs_isfft(blocks,carriers):
    """Block-major Doppler, delay -> block-major time, frequency."""
    return np.kron(dft(blocks).conj().T,dft(carriers))


@dataclass(frozen=True)
class Waveform:
    G: np.ndarray
    A: np.ndarray
    guard_samples: int
    coordinates: str
    physical_rx_basis: str
    configuration: str


def classic_bank(fft,cp,active,blocks,*,max_doppler_index=.1,seed=1340301):
    """Provide analysis in each waveform's natural coordinates and equal-sample G."""
    bins=len(active)
    n=fft+cp
    g_block=ofdm_block(fft,cp,active)
    g0=np.kron(np.eye(blocks),g_block)
    a=np.kron(np.eye(blocks),np.pad(g_block[cp:].conj().T*np.sqrt(n/fft),((0,0),(cp,0))))
    rng=np.random.default_rng(seed)
    dft_block=np.kron(np.eye(blocks),dft(bins))
    otfs=otfs_isfft(blocks,bins)
    rotations={
        "CP":np.eye(bins*blocks),"DFT-s-OFDM":dft_block,"DFT-frame":dft(bins*blocks),
        "Haar-block-fixed":np.kron(np.eye(blocks),haar(bins,rng)),
        "Haar-frame-fixed":haar(bins*blocks,rng),"OTFS-full-CP":otfs,
    }
    waves={}
    for name,right in rotations.items():
        domain="delay-Doppler" if name.startswith("OTFS") else "symbol coordinates"
        waves[name]=Waveform(g0@right,right.conj().T@a,cp*blocks,domain,
                             "all reserved OFDM active-bin observations", "equal-duration")
    for label,index in (("AFDM-fixed",.1),("AFDM-profile",max_doppler_index)):
        c1,c2,_=afdm_parameters(fft,index)
        block=afdm_block(fft,cp,active,c1,c2)
        mod=np.kron(np.eye(blocks),block)
        # DAFT equals a time chirp derotation, FFT, active-bin selection, and
        # one opposite quadratic phase per observed DAFT coordinate.
        demod=np.kron(np.eye(blocks),np.pad(block[cp:].conj().T*np.sqrt(n/fft),((0,0),(cp,0))))
        waves[label]=Waveform(mod,demod,cp*blocks,"DAFT","chirp demodulation, active DAFT bins","equal-duration")
    core=np.kron(np.eye(blocks),ofdm_block(fft,0,active))@otfs
    with_guard=np.concatenate((core[-cp:] if cp else core[:0],core))
    with_guard*=np.linalg.norm(g0)/np.linalg.norm(with_guard)
    receive=np.pad(core.conj().T,((0,0),(cp,0)))
    waves["OTFS-frame-CP"]=Waveform(with_guard,receive,cp,"delay-Doppler",
                                    "frame CP then rectangular analysis and SFFT","native-duration")
    return waves


def classical_waveforms(g0,fft,cp,active,blocks,*,max_doppler_index=.1,seed=1340301):
    """Return equal-duration matrices for external candidate selection.

    A common physical A can be applied to all returned candidates. Its use and
    resulting limitations on DAFT observation must be labelled by caller.
    """
    return {n:w.G*(np.linalg.norm(g0)/np.linalg.norm(w.G))
            for n,w in classic_bank(fft,cp,active,blocks,max_doppler_index=max_doppler_index,seed=seed).items()
            if w.configuration=="equal-duration"}


def two_frame_resources(g,words,ref_words,cutoff,oversampling=4):
    """Out-of-band energy on consecutive independently modulated frames."""
    from scipy.signal import resample

    payload=words@g.T
    adjacent=ref_words@g.T
    if len(words)!=len(ref_words):
        raise ValueError("Adjacent frame banks must be paired in size")
    stream=np.concatenate((payload,adjacent),axis=1)
    up=resample(stream,stream.shape[1]*oversampling,axis=1)
    # Two guard-inclusive frames share the same spectral estimation interval.
    spectrum=abs(np.fft.fft(up,axis=1))**2
    oob=abs(np.fft.fftfreq(len(up[0]),1/oversampling))>cutoff
    w=abs(up)**2
    return dict(occupied_samples=int(g.shape[0]),net_payload=int(g.shape[1]),
                mean_energy=float(np.linalg.norm(g)**2),
                total_oob_db=float(10*np.log10(spectrum[:,oob].sum()/spectrum.sum())),
                p99_frame_papr_db=float(10*np.log10(np.quantile(w.max(axis=1)/w.mean(axis=1),.99))),
                boundary_step_energy=float(np.mean(abs(adjacent[:,0]-payload[:,-1])**2)))
