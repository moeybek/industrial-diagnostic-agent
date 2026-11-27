# Hydraulic test rig: system description

Source: UCI dataset documentation and Helwig, Pignanelli, Schütze (2015),
"Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics",
I2MTC 2015. Summarised for this project.

## System overview

The test rig consists of a primary working circuit and a secondary
cooling-filtration circuit, connected via the oil tank. The system repeats
constant load cycles of 60 seconds and measures process values such as
pressures, volume flows and temperatures.

Four hydraulic components can degrade:

- Cooler (in the cooling-filtration circuit): removes heat from the oil.
  Condition expressed as cooling efficiency in percent.
- Directional valve (in the working circuit): switches the oil flow during the
  load cycle. Degradation shows as switching lag.
- Main pump: internal leakage means part of the pumped oil flows back
  internally instead of into the system.
- Hydraulic accumulator: a pressure vessel pre-charged with nitrogen that
  stores pressurised oil and smooths pressure peaks. Degradation shows as
  reduced pre-charge pressure (nominal 130 bar).

## Sensors

| Sensor | Quantity | Unit | Sampling rate |
|---|---|---|---|
| PS1-PS6 | Pressure | bar | 100 Hz |
| EPS1 | Motor power | W | 100 Hz |
| FS1, FS2 | Volume flow | l/min | 10 Hz |
| TS1-TS4 | Temperature | °C | 1 Hz |
| VS1 | Vibration | mm/s | 1 Hz |
| CE | Cooling efficiency (virtual, calculated) | % | 1 Hz |
| CP | Cooling power (virtual, calculated) | kW | 1 Hz |
| SE | Efficiency factor | % | 1 Hz |

Virtual sensors are calculated from other measurements. They are not
independent evidence: if both the temperatures and CE deviate, this may be a
single effect seen twice.

The exact position of each sensor in the circuit is shown in the schematic in
the paper cited above.
