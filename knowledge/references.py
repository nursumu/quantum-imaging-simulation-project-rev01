"""Bibliography.

Project literature (Part XX). Bibliographic details and DOIs of the seven
project references were checked against publisher / repository records on
2026-12-07 (verified=True). Background textbooks and supporting papers are
listed without DOIs where these have not been verified (verified=False) —
no DOI is ever invented.

'finding' summarises the publication's EXPERIMENTAL/THEORETICAL result;
'project_use' states how it relates to the CURRENT project's COMPUTATIONAL
hypotheses (never a claim that the project reproduces the paper).
"""

REFERENCES = [
    dict(key="he2023", authors="Z. He, Y. Zhang, X. Tong, L. Li, L. V. Wang", year=2023,
         title="Quantum microscopy of cells at the Heisenberg limit",
         venue="Nature Communications 14, 2441", doi="10.1038/s41467-023-38191-4", verified=True,
         kind="experiment",
         finding="Wide-field quantum microscopy by coincidence (QMC) with balanced path lengths, EMCCD detection, applied to cancer cells.",
         project_use="Motivates H1 / Ch3 balanced-path N=2 coincidence model; the project tests under equal dose/time whether such an advantage survives loss and background."),
    dict(key="brida2010", authors="G. Brida, M. Genovese, I. Ruo Berchera", year=2010,
         title="Experimental realization of sub-shot-noise quantum imaging",
         venue="Nature Photonics 4, 227–230", doi="10.1038/nphoton.2010.29", verified=True, kind="experiment",
         finding="Sub-shot-noise imaging of a weak absorber using spatial correlations of twin beams.",
         project_use="Reference for quantum correlations vs. classical correlated control (H4, Ch2)."),
    dict(key="ono2013", authors="T. Ono, R. Okamoto, S. Takeuchi", year=2013,
         title="An entanglement-enhanced microscope", venue="Nature Communications 4, 2426",
         doi="10.1038/ncomms3426", verified=True, kind="experiment",
         finding="Confocal-type DIC microscope illuminated by an N=2 entangled (NOON) photon source; SNR beyond the standard quantum limit.",
         project_use="Basis of the Ch5 N=2 quantum phase/DIC model; Ch4 classical DIC is its matched reference."),
    dict(key="paniate2026", authors="A. Paniate, G. Ortolano, S. Soman, M. Genovese, I. Ruo-Berchera", year=2026,
         title="High-resolution quantum-enhanced phase imaging of cells", venue="Optica 13(3), 375–385",
         doi="10.1364/OPTICA.575944", verified=True, kind="experiment",
         finding="Sub-shot-noise quantitative phase imaging of cells (transport-of-intensity approach) at NA-limited resolution.",
         project_use="Context for phase-imaging comparisons (H2); a different (non-NOON) scheme, not simulated here."),
    dict(key="casacio2021", authors="C. A. Casacio, L. S. Madsen, A. Terrasson, M. Waleed, K. Barnscheidt, B. Hage, M. A. Taylor, W. P. Bowen",
         year=2021, title="Quantum-enhanced nonlinear microscopy", venue="Nature 594, 201–206",
         doi="10.1038/s41586-021-03528-w", verified=True, kind="experiment",
         finding="Coherent Raman microscope with quantum-correlated (squeezed) light; SNR beyond the photodamage limit.",
         project_use="Background on dose-limited quantum advantage; not a modelled channel."),
    dict(key="tsang2009", authors="M. Tsang", year=2009,
         title="Quantum Imaging beyond the Diffraction Limit by Optical Centroid Measurements",
         venue="Physical Review Letters 102, 253601", doi="10.1103/PhysRevLett.102.253601", verified=True,
         kind="theory", finding="Proposes optical centroid measurements to reach de Broglie resolution with non-classical states.",
         project_use="Motivates H3 centroid analysis; the project tests it with full loss accounting."),
    dict(key="kolkiran2024", authors="A. Kolkıran", year=2024,
         title="Subwavelength resolution using the near field of quantum emitters", venue="Optics Letters 49, 1676–1679",
         doi="10.1364/OL.514768", verified=True, kind="theory",
         finding="Combines quantum interference of single-photon emitters with their near field for subwavelength resolution.",
         project_use="Background on quantum resolution enhancement (evanescent components handled in the ASM module)."),
    # background (not verified here; no DOI given)
    dict(key="goodman", authors="J. W. Goodman", year=None, title="Introduction to Fourier Optics", venue="textbook",
         doi="", verified=False, kind="textbook", finding="", project_use="ASM, coherent/incoherent imaging, pupil, OTF."),
    dict(key="saleh", authors="B. E. A. Saleh, M. C. Teich", year=None, title="Fundamentals of Photonics", venue="textbook",
         doi="", verified=False, kind="textbook", finding="", project_use="Optics and photon-detection fundamentals."),
    dict(key="mandel_wolf", authors="L. Mandel, E. Wolf", year=1995, title="Optical Coherence and Quantum Optics",
         venue="textbook", doi="", verified=False, kind="textbook", finding="",
         project_use="Coherence theory, Gaussian Schell model, photocount statistics."),
    dict(key="walborn", authors="S. P. Walborn, C. H. Monken, S. Pádua, P. H. Souto Ribeiro", year=2010,
         title="Spatial correlations in parametric down-conversion", venue="Physics Reports (review)", doi="",
         verified=False, kind="review", finding="", project_use="Double-Gaussian biphoton model, EPR correlations."),
    dict(key="mancini", authors="S. Mancini, V. Giovannetti, D. Vitali, P. Tombesi", year=2002,
         title="Entangling macroscopic oscillators exploiting radiation pressure", venue="Physical Review Letters",
         doi="", verified=False, kind="theory", finding="", project_use="Product form of the EPR separability criterion."),
    dict(key="kay", authors="S. M. Kay", year=1993, title="Fundamentals of Statistical Signal Processing: Estimation Theory",
         venue="textbook", doi="", verified=False, kind="textbook", finding="", project_use="Fisher information, CRB, MLE."),
]

BY_KEY = {r["key"]: r for r in REFERENCES}


def cite(key):
    r = BY_KEY.get(key)
    if not r:
        return key
    y = f" ({r['year']})" if r["year"] else ""
    doi = f" doi:{r['doi']}" if r["doi"] else ""
    return f"{r['authors']}{y}. {r['title']}. {r['venue']}.{doi}"
