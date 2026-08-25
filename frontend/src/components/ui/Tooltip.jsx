import React, { useState, useRef } from 'react'

export const Tooltip = ({ content, children, side = 'top' }) => {
  const [visible, setVisible] = useState(false)
  const ref = useRef(null)
  const positions = {
    top: 'bottom-full left-1/2 -translate-x-1/2 mb-2',
    bottom: 'top-full left-1/2 -translate-x-1/2 mt-2',
    left: 'right-full top-1/2 -translate-y-1/2 mr-2',
    right: 'left-full top-1/2 -translate-y-1/2 ml-2',
  }

  return (
    <span
      ref={ref}
      className="relative inline-block"
      onMouseEnter={() => setVisible(true)}
      onMouseLeave={() => setVisible(false)}
      onFocus={() => setVisible(true)}
      onBlur={() => setVisible(false)}
    >
      {children}
      {visible && (
        <span
          role="tooltip"
          className={['absolute z-50 px-2.5 py-1.5 text-xs text-white bg-gray-900 rounded-md whitespace-nowrap pointer-events-none', positions[side]].join(' ')}
        >
          {content}
        </span>
      )}
    </span>
  )
}

export default Tooltip
