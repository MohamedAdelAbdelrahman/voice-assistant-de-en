# Alarm codes and fixes (EN)

Fictional document for the demo plant Muster Feinkost (lines 1–3, machines 1–8).
`alarms.de.md` has the same sections with the same IDs.

## [E-710] Metal detector: foreign body detected
Meaning: the metal detector MD-310 found metal in a pack. The reject flap pushed the pack into the locked reject bin and the belt stopped.
Steps: do not open the reject bin yourself: only the shift leader or quality assurance has the key. Quality assurance checks the rejected pack and decides whether the batch is blocked. Run the test pieces (ferrous, non-ferrous, stainless steel) through the detector before restarting. Write the event into the CCP log.
Safety: never switch off or bridge the metal detector to keep the line running. It is a critical control point (CCP).
Keywords: metal detector, foreign body, metal, reject, bin, CCP, test piece, quality

## [E-720] Sealing temperature too low
Meaning: the sealing tool of the thermoformer TZ-210 is below 160 °C. Seals would leak, so the machine stops.
Steps: wait five minutes for the tool to heat up again. Check that the sealing plate is free of product and film residue. If the alarm comes back, check the heating cartridge and create a ticket with priority high. Packs from the last ten minutes go to quality assurance for a seal test.
Safety: the sealing tool is hot even when the alarm says too low. Wear heat-resistant gloves and lock out the machine before reaching in.
Keywords: sealing, seal, temperature, cold, leaking, thermoformer, heating, tray

## [W-730] Top film roll almost empty
Meaning: less than 50 metres of top film are left on the roll.
Steps: prepare a new roll of the same film type (see the product sheet). At the next stop, change the roll, splice the film with the splicing tape and check the print register on the first packs.
Safety: film rolls weigh up to 25 kg: use the roll lifter.
Keywords: film, roll, foil, change, splice, empty, top film

## [E-740] Label missing or unreadable
Meaning: the label check camera after the labeller ET-230 found a pack without a readable label. The pack was rejected.
Steps: check the label roll and the ribbon of the printer. Clean the print head with the cleaning pen. Check that the batch number and the use-by date on the next label are correct before restarting.
Keywords: label, labeller, printer, ribbon, barcode, date, batch

## [W-750] Product temperature above 6 °C
Meaning: the chilled product at the doser D-120 is warmer than 6 °C. The cold chain is a critical control point.
Steps: tell the shift leader. Product that was above 7 °C for more than 30 minutes must be blocked by quality assurance. Check that the cold room door is closed and that product is not waiting on the line during breaks.
Keywords: temperature, warm, chilled, cold chain, cooling, cold room, CCP

## [BLADE] Changing the slicer blade
Steps: stop the slicer SL-110, switch off the main switch and lock it with your own padlock. Wait until the blade has stopped. Put on cut-resistant gloves. Fit the blade guard before you loosen the blade, and carry the blade only in its transport case. After the change, clean and disinfect the blade area.
Safety: never reach into the slicer without lockout. Only trained staff may change the blade.
Keywords: slicer, blade, knife, change, sharpen, cut, gloves, lockout
