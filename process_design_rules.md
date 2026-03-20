1. Fit each layout within a `1.2 cm x 1.2 cm` square. If you want different designs on different dies, place them in separate `.gds` files.

2. You do not need alignment marks on your die, except for the passivation group.

3. Center your design around the origin `(0, 0)`.

4. Use layer `1/0` for `W`, layer `2/0` for `Al2O3` and `ITO`, and layer `3/0` for `Ni/Au`.

5. Leave a `1.5 mm x 1.5 mm` blank space at the bottom-right corner of the `1.2 cm x 1.2 cm` square for the die label.

6. All probing pads must be `Ni/Au`, with a minimum size of `100 um x 100 um`.

7. If you need more than 3 probes in one measurement, place the metal pads at different corners instead of in a straight line.

8. For long metal wires, use a minimum width of `5 um`.

9. A conservative transistor design for yield is `W >= 20 um`, `Lg >= 5 um`, and `Lov >= 5 um`.
For better circuit performance, you do not have to stay with these conservative values. You can try the sizes provided in the SPICE simulation zip file shared on Canvas and by email.

10. Label each cell clearly so you know which parameters you are probing.

11. Expect 5 dies per group on the wafer. If you want more dies for simpler test structures, you may divide one die into 4 sub-dies with `0.3 cm x 0.3 cm` design space each. Those sub-dies do not need extra die-label space. Please let us know and send the `.gds` file for those sub-dies.

12. If your group is building multi-transistor circuits, please try the simulation tool on Canvas and let us know about any challenges. Good simulation before layout generation is very helpful.

13. Target wire resistance of roughly `10 ohms`.

14. Static-voltage wires may cross underneath using the `W` layer, or run in parallel.

15. Test the inverter with two versions of the transistor configuration.