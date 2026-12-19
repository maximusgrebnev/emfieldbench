"""Visualization: PyVista + VTK + PyVistaQt (M8, PLAN.md §9 decision).

VTK/PyVista objects must stay out of the solver and data model; solve in
worker threads, update scenes on the GUI thread.
"""
