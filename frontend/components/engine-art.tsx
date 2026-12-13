/** Isometric illustration of a queue merging into a single execution stack. */
export default function EngineArt({ count = 4 }: { count?: number }) {
  return (
    <svg className="engine-art" viewBox="0 0 620 455" aria-hidden="true">
      <defs>
        <linearGradient id="lid" x1="0" y1="0" x2="1" y2="1">
          <stop stopColor="#73caff" />
          <stop offset=".44" stopColor="#4275ff" />
          <stop offset="1" stopColor="#3026df" />
        </linearGradient>
        <linearGradient id="left">
          <stop stopColor="#458aff" />
          <stop offset="1" stopColor="#2342e9" />
        </linearGradient>
        <linearGradient id="right">
          <stop stopColor="#1428bf" />
          <stop offset="1" stopColor="#4736f5" />
        </linearGradient>
        <linearGradient id="ice" x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="#fff" />
          <stop offset="1" stopColor="#c5e1ff" />
        </linearGradient>
        <linearGradient id="base">
          <stop stopColor="#c9e1ff" />
          <stop offset=".5" stopColor="#eef6ff" />
          <stop offset=".51" stopColor="#b6cbff" />
          <stop offset="1" stopColor="#9db8ff" />
        </linearGradient>
        <pattern id="grid" width="58" height="32" patternUnits="userSpaceOnUse">
          <path
            d="M0 16 29 0 58 16 29 32Z"
            fill="none"
            stroke="#658dff"
            strokeWidth=".65"
          />
          <circle cx="29" r="1.8" fill="#5980fd" />
        </pattern>
        <radialGradient id="fade">
          <stop stopColor="white" />
          <stop offset="1" stopColor="white" stopOpacity="0" />
        </radialGradient>
        <mask id="falloff">
          <ellipse cx="310" cy="230" rx="330" ry="220" fill="url(#fade)" />
        </mask>
        <filter id="blur" x="-60%" y="-60%" width="220%" height="220%">
          <feGaussianBlur stdDeviation="15" />
        </filter>
        <path
          id="face"
          d="M-126 -6 -10 -70Q0 -75 10 -70L126 -6Q137 0 126 6L10 70Q0 75 -10 70L-126 6Q-137 0 -126 -6Z"
        />
        <path
          id="side"
          d="M-131 0V26Q-131 30 -126 33L-10 97Q0 102 10 97L126 33Q131 30 131 26V0L0 70Z"
        />
        <g id="packet">
          <path d="M-14 0 0-8 14 0 0 8Z" fill="#7ddfff" />
          <path d="M-14 0 0 8V24L-14 16Z" fill="#229eff" />
          <path d="M14 0 0 8V24L14 16Z" fill="#3156ee" />
        </g>
      </defs>
      <g mask="url(#falloff)">
        <path fill="url(#grid)" opacity=".36" d="M0 0H620V455H0Z" />
      </g>
      <g transform="translate(310 257)">
        <use
          href="#face"
          y="55"
          fill="#2858ef"
          opacity=".38"
          filter="url(#blur)"
        />
        {[-1, 1].map((side) => (
          <g key={side} transform={"scale(" + side + " 1)"}>
            {[0, 1, 2, 3].map((i) => (
              <g key={i} opacity={i < count ? 1 : 0.25}>
                <path
                  d={`M75 ${-26 + 16 * i} l58 32 62 -34 ${i % 2 ? "v-53l67 -37" : "l" + (48 + 18 * i) + " " + (-27 - i * 10)}`}
                  fill="none"
                  stroke="#709cff"
                  strokeWidth="1.65"
                />
                <use
                  href="#packet"
                  x={i % 2 ? 262 : 243 + 18 * i}
                  y={-52 + 16 * i + (i % 2 ? -90 : -27 - i * 10)}
                  opacity={side === 1 ? 0.85 : 1}
                />
              </g>
            ))}
            {[0, 1, 2].map((i) => (
              <path
                key={i}
                d={`M${22 + i * 29} 45 l90 50 v${30 - i * 16} l53 29`}
                fill="none"
                stroke="#95b7fd"
                strokeWidth="1.5"
              />
            ))}
            <circle cx="165" cy="154" r="4" fill="#3c7cff" />
            <circle cx="194" cy="138" r="4" fill="#3c7cff" />
          </g>
        ))}
        {[0, -52, -104].map((y, i) => (
          <g key={y} transform={"translate(0 " + y + ")"}>
            <use
              href="#side"
              fill={i === 2 ? "url(#left)" : "url(#base)"}
              stroke={i === 2 ? "#1631e2" : "#a5c4fe"}
            />
            {i === 2 && (
              <path
                d="M0 70V99Q5 100 10 97L126 33Q131 30 131 26V0Z"
                fill="url(#right)"
              />
            )}
            <use
              href="#face"
              fill={i === 2 ? "url(#lid)" : "url(#ice)"}
              stroke={i === 2 ? "#8bd6ff" : "#acc9ff"}
              strokeWidth="1.5"
            />
            <use
              href="#face"
              transform="scale(.89)"
              fill={i === 2 ? "none" : "#326bff"}
              stroke={i === 2 ? "#9bd5ff" : "#4b94ff"}
              opacity={i === 2 ? 0.46 : 0.74}
            />
            {i !== 2 && (
              <use href="#face" y="-6" transform="scale(.84)" fill="#48e8ff" />
            )}
            {[0, 1, 2].map((j) => (
              <ellipse
                key={j}
                cx={-110 + j * 10}
                cy={26 + 5.5 * j}
                rx="2.4"
                ry="3.2"
                fill={i === 2 ? "#95faff" : "#436fee"}
              />
            ))}
            {Array.from({ length: 11 }, (_, j) => (
              <path
                key={j}
                d={`M${47 + j * 6} ${53 - j * 3.3}v11`}
                stroke={i === 2 ? "#799cff" : "#789df3"}
                strokeWidth="2"
              />
            ))}
          </g>
        ))}
        <g fill="white" transform="translate(0 -104) scale(1 .83)">
          <path d="M0-41 52-14 0 13 -52-14Z" />
          <path d="m-52 2 11-6 41 22 41-22 11 6-52 28Z" opacity=".85" />
          <path d="m-52 18 11-6 41 22 41-22 11 6-52 28Z" opacity=".65" />
        </g>
      </g>
    </svg>
  );
}
