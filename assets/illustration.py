"""Illustration used on the Problem Definition step.

Placeholder artwork: a balance scale in front of a signpost, drawn as inline
SVG in the app's teal palette. It lives here on its own so the real artwork
can replace it by swapping this one function's return value.
"""


def balance_scale_svg(width=360, height=400):
    """Return the inline SVG markup for the step-1 illustration."""
    return f"""
<svg class="dss-illustration" width="{width}" height="{height}" viewBox="0 0 360 400"
     xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Balance scale in front of a signpost with three alternative signs">
  <defs>
    <linearGradient id="dssMetal" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6ff2e3"/>
      <stop offset="45%" stop-color="#2fd4c4"/>
      <stop offset="100%" stop-color="#0d9488"/>
    </linearGradient>
    <linearGradient id="dssPlate" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#12968c"/>
      <stop offset="55%" stop-color="#0f766e"/>
      <stop offset="100%" stop-color="#0a5f59"/>
    </linearGradient>
    <linearGradient id="dssPlateTop" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#6ff2e3" stop-opacity="0.15"/>
      <stop offset="50%" stop-color="#6ff2e3" stop-opacity="0.75"/>
      <stop offset="100%" stop-color="#6ff2e3" stop-opacity="0.15"/>
    </linearGradient>
    <radialGradient id="dssPanShade" cx="50%" cy="20%" r="80%">
      <stop offset="0%" stop-color="#6ff2e3" stop-opacity="0.55"/>
      <stop offset="70%" stop-color="#0f766e" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#053b39" stop-opacity="0.55"/>
    </radialGradient>
    <radialGradient id="dssHalo" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#2fd4c4" stop-opacity="0.30"/>
      <stop offset="60%" stop-color="#2fd4c4" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#2fd4c4" stop-opacity="0"/>
    </radialGradient>
    <filter id="dssGlow" x="-60%" y="-60%" width="220%" height="220%">
      <feGaussianBlur stdDeviation="3" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <!-- soft halo behind the whole scene -->
  <ellipse cx="180" cy="210" rx="170" ry="185" fill="url(#dssHalo)"/>

  <!-- signpost behind the scale -->
  <g opacity="0.95">
    <rect x="177" y="30" width="7" height="215" rx="3.5" fill="url(#dssMetal)" opacity="0.55"/>
    <circle cx="180.5" cy="27" r="9" fill="none" stroke="url(#dssMetal)" stroke-width="3"/>
    <g filter="url(#dssGlow)">
      <path d="M122 52 h94 l22 15 -22 15 h-94 z" fill="url(#dssPlate)" opacity="0.92"/>
      <path d="M122 52 h94" stroke="url(#dssPlateTop)" stroke-width="1.4" opacity="0.55"/>
      <path d="M238 96 h-94 l-22 15 22 15 h94 z" fill="url(#dssPlate)" opacity="0.80"/>
      <path d="M238 96 h-94" stroke="url(#dssPlateTop)" stroke-width="1.4" opacity="0.45"/>
      <path d="M138 140 h94 l22 15 -22 15 h-94 z" fill="url(#dssPlate)" opacity="0.66"/>
      <path d="M138 140 h94" stroke="url(#dssPlateTop)" stroke-width="1.4" opacity="0.35"/>
    </g>
    <text x="140" y="72" fill="#eaf2f8" font-size="11.5" font-family="Poppins, sans-serif" opacity="0.92">Alternative A</text>
    <text x="134" y="116" fill="#eaf2f8" font-size="11.5" font-family="Poppins, sans-serif" opacity="0.86">Alternative B</text>
    <text x="156" y="160" fill="#eaf2f8" font-size="11.5" font-family="Poppins, sans-serif" opacity="0.78">Alternative C</text>
  </g>

  <!-- balance scale in front -->
  <g filter="url(#dssGlow)">
    <circle cx="180" cy="196" r="7" fill="url(#dssMetal)"/>
    <path d="M110 206 Q180 190 250 206" fill="none" stroke="url(#dssMetal)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="110" cy="206" r="4.5" fill="url(#dssMetal)"/>
    <circle cx="250" cy="206" r="4.5" fill="url(#dssMetal)"/>

    <!-- chains -->
    <g stroke="url(#dssMetal)" stroke-width="1.6" opacity="0.9">
      <path d="M110 210 L84 258"/><path d="M110 210 L110 258"/><path d="M110 210 L136 258"/>
      <path d="M250 210 L224 258"/><path d="M250 210 L250 258"/><path d="M250 210 L276 258"/>
    </g>

    <!-- pans -->
    <path d="M74 258 h72 a36 20 0 0 1 -72 0 z" fill="url(#dssPanShade)"/>
    <path d="M214 258 h72 a36 20 0 0 1 -72 0 z" fill="url(#dssPanShade)"/>
    <path d="M74 258 h72" stroke="#6ff2e3" stroke-width="2" opacity="0.7"/>
    <path d="M214 258 h72" stroke="#6ff2e3" stroke-width="2" opacity="0.7"/>

    <!-- column and base -->
    <rect x="175" y="196" width="10" height="120" rx="5" fill="url(#dssMetal)"/>
    <ellipse cx="180" cy="318" rx="34" ry="9" fill="url(#dssMetal)" opacity="0.9"/>
  </g>

  <!-- elliptical ground rings -->
  <g fill="none" stroke="url(#dssMetal)" opacity="0.55">
    <ellipse cx="180" cy="330" rx="104" ry="22" stroke-width="1.4"/>
    <ellipse cx="180" cy="336" rx="140" ry="30" stroke-width="1" opacity="0.7"/>
  </g>
  <ellipse cx="180" cy="330" rx="104" ry="22" fill="url(#dssHalo)"/>
</svg>
"""
