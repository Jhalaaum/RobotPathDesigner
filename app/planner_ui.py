"""Map-first UI for the experimental hybrid navigator. Drop-in replacement."""
from PySide6.QtCore import Qt, Signal, QTimer, QPointF
from PySide6.QtGui import QAction, QColor, QPen, QPixmap, QBrush, QPainter, QKeySequence, QPolygonF, QImage
from PySide6.QtWidgets import (QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QDoubleSpinBox, QPushButton, QComboBox, QPlainTextEdit, QGraphicsScene,
    QGraphicsView, QMessageBox, QSplitter, QWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QCheckBox, QGroupBox, QGraphicsItem)
from actions import Drive, LineTrack, TrackToIntersection, Program, to_pybricks
from planner import (Pose, generate_navigation_alternatives, calculate_end_pose,
                     evaluate_candidate, estimate_execution_time, score_candidate)
import math
import numpy as np
from collision import CollisionChecker, Obstacle, transform_polygon
from sensor_geometry import raster_edge_validator
from uncertainty import predict_route_uncertainty
from planner import SearchCancelled
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace


class DestinationView(QGraphicsView):
    destinationClicked = Signal(float, float)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            self.destinationClicked.emit(point.x(), point.y())
            event.accept()
            return
        super().mousePressEvent(event)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        if 0.05 < self.transform().m11() * factor < 12:
            self.scale(factor, factor)
        event.accept()


def install_planner(window):
    menu = window.menuBar().addMenu('Planner')
    action = QAction('Plan route…', window)
    action.setShortcut(QKeySequence('Ctrl+Shift+P'))
    action.triggered.connect(lambda: open_planner(window))
    menu.addAction(action)


def open_planner(window):
    canvas = window.canvas
    overlay = canvas.navigation_overlay
    if canvas.background_image is None:
        QMessageBox.information(window, 'Navigation planner', 'Import a game mat first.')
        return
    if overlay.graph is None:
        overlay.build()
        for item in overlay.items:
            item.setVisible(overlay.action.isChecked())
    graph = overlay.graph
    if graph is None:
        return
    origin = canvas.waypoints[0].scenePos() if canvas.waypoints else canvas.robot_item.scenePos()
    local = canvas.background.mapFromScene(origin)
    start = Pose(local.x(), local.y(), float(canvas.robot.initial_heading))
    scale = graph.pixels_per_mm
    width, height = canvas.background_image.width(), canvas.background_image.height()
    footprint = [(p.x()/canvas.robot_item.pixels_per_mm,p.y()/canvas.robot_item.pixels_per_mm) for p in canvas.robot_item.vertices]
    obstacle_items = []
    for item in canvas.field_objects:
        rect=item.rect()
        points=[rect.topLeft(),rect.topRight(),rect.bottomRight(),rect.bottomLeft()]
        pts=[canvas.background.mapFromScene(item.mapToScene(p)) for p in points]
        obstacle_items.append((item.data["kind"],Obstacle(item.data["name"],tuple((p.x(),p.y()) for p in pts))))
    img=canvas.background_image.convertToFormat(QImage.Format.Format_RGB888)
    rgb=np.frombuffer(img.constBits(),dtype=np.uint8).reshape(img.height(),img.bytesPerLine())[:,:img.width()*3].reshape(img.height(),img.width(),3)
    # Pure numpy arrays are safe for worker use; never access a QImage off-thread.
    rgb = np.array(rgb, copy=True)
    robot_snapshot = SimpleNamespace(**{
        key: getattr(canvas.robot, key) for key in (
            'wheel_diameter','axle_track','sensor_x_mm','sensor_y_mm',
            'sensor_diameter_mm') if hasattr(canvas.robot,key)})
    validator=raster_edge_validator(rgb,scale,robot_snapshot)
    dialog = QDialog(window)
    dialog.setWindowTitle('Route planner')
    dialog.resize(1180, 760)
    screen = window.screen().availableGeometry()
    dialog.resize(min(1180, int(screen.width()*0.94)), min(760, int(screen.height()*0.9)))
    layout = QVBoxLayout(dialog)
    heading = QLabel('Plan your next route'); heading.setStyleSheet('font-size: 21px; font-weight: 600;')
    layout.addWidget(heading)
    layout.addWidget(QLabel('1  Pick a destination on the mat     →     2  Compare routes     →     3  Apply and edit'))
    split = QSplitter(Qt.Orientation.Horizontal); layout.addWidget(split, 1)
    left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
    right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0)
    split.addWidget(left); split.addWidget(right); split.setStretchFactor(0, 3); split.setStretchFactor(1, 2)
    split.setSizes([700,440])
    tools = QHBoxLayout(); tools.addWidget(QLabel('Click anywhere on the mat to set destination.'))
    tools.addStretch(); fit = QPushButton('Fit map'); tools.addWidget(fit); ll.addLayout(tools)
    scene = QGraphicsScene(dialog)
    view = DestinationView(scene); view.setRenderHint(QPainter.RenderHint.Antialiasing)
    view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
    ll.addWidget(view, 1)
    legend = QLabel('● Start     ◆ Destination     Blue: drive     Green: chassis tracking     Gold dots: sensor path     ★: intersection stop')
    legend.setWordWrap(True); ll.addWidget(legend)
    coords = QGroupBox('Destination relative to start (mm)'); cl = QHBoxLayout(coords)
    x = QDoubleSpinBox(); y = QDoubleSpinBox()
    for spin, lo, hi in [(x,-start.x/scale,(width-1-start.x)/scale),(y,-start.y/scale,(height-1-start.y)/scale)]:
        spin.setDecimals(2); spin.setRange(lo,hi); spin.setSingleStep(10); spin.setSuffix(' mm'); spin.setKeyboardTracking(False)
    cl.addWidget(QLabel('X →')); cl.addWidget(x); cl.addWidget(QLabel('Y ↓')); cl.addWidget(y)
    ll.addWidget(coords)
    # The demo's existing debug route ends near a barrier. Start the planner
    # at a known clear demonstration target; clicking the mat still overrides it.
    is_demo=(abs(start.x-430.0)<1 and abs(start.y-595.5)<1 and
             any(o.name == "Mosaic frame (3 x 4)" for _,o in obstacle_items))
    if is_demo:
        x.setValue(0); y.setValue((350.0-start.y)/scale)
    elif len(canvas.waypoints)>1:
        end = canvas.background.mapFromScene(canvas.waypoints[-1].scenePos())
        x.setValue((end.x()-start.x)/scale); y.setValue((end.y()-start.y)/scale)
    else:
        x.setValue(300)
    options = QHBoxLayout(); auto = QCheckBox('Auto-plan'); auto.setChecked(True); options.addWidget(auto)
    budget = QComboBox(); budget.addItem('Quick search',30); budget.addItem('Standard search',60); budget.addItem('Deeper search',180); budget.setCurrentIndex(1)
    options.addWidget(budget); generate = QPushButton('Generate routes'); options.addWidget(generate); rl.addLayout(options)
    search_mode=QComboBox(); search_mode.addItem('Two-stage (recommended)', 'two_stage'); search_mode.addItem('Legacy candidate search', 'legacy')
    rl.addWidget(search_mode)
    physical = QGroupBox("Physical constraints — draft defaults"); pl = QVBoxLayout(physical)
    check = QCheckBox("Check obstacles and mat boundary"); check.setChecked(True); pl.addWidget(check)
    movable = QCheckBox("Include movable / mission objects"); movable.setToolTip("Off by default: demo mission-object locations are approximate. Enable for fixed, verified placements."); movable.setChecked(False); pl.addWidget(movable)
    settings = QHBoxLayout(); settings.addWidget(QLabel("Clearance")); margin=QDoubleSpinBox(); margin.setRange(0,50); margin.setValue(3); margin.setSuffix(" mm"); settings.addWidget(margin)
    settings.addWidget(QLabel("Line width")); line_width=QDoubleSpinBox(); line_width.setRange(5,65); line_width.setValue(20); line_width.setSuffix(" mm"); settings.addWidget(line_width); pl.addLayout(settings)
    raster = QCheckBox("Verify tracking edge against mat image"); raster.setChecked(True); raster.setToolTip("Check the predicted sensor path for a dark/light edge. Adjust line width if no tracking routes appear."); pl.addWidget(raster); rl.addWidget(physical)
    preference = QCheckBox('Prefer useful line tracking (when a reasonable alternative)')
    preference.setChecked(True)
    preference.setToolTip('A modest, bounded ranking bonus for meaningful tracking sections. Short or long-detour routes receive no special advantage.')
    rl.addWidget(preference)
    reliability = QCheckBox('Reliability-aware ranking (experimental)')
    reliability.setChecked(True)
    reliability.setToolTip('Ranks by time, route complexity and estimated final/peak positioning uncertainty. Model is not calibrated.')
    rl.addWidget(reliability)
    weight_row = QHBoxLayout(); weight_row.addWidget(QLabel('Reliability weighting'))
    reliability_weight = QDoubleSpinBox(); reliability_weight.setRange(0, 5); reliability_weight.setSingleStep(0.25); reliability_weight.setDecimals(2); reliability_weight.setValue(1.0)
    weight_row.addWidget(reliability_weight); rl.addLayout(weight_row)
    accuracy_box = QGroupBox('Destination accuracy requirements (experimental)')
    accuracy_row = QHBoxLayout(accuracy_box)
    accuracy_row.addWidget(QLabel('Position 1σ ≤'))
    pos_tolerance = QDoubleSpinBox(); pos_tolerance.setRange(1, 250)
    pos_tolerance.setValue(20); pos_tolerance.setDecimals(1)
    pos_tolerance.setSuffix(' mm'); pos_tolerance.setToolTip(
        'Planning threshold for predicted radial position standard deviation; not a guarantee.')
    accuracy_row.addWidget(pos_tolerance)
    accuracy_row.addWidget(QLabel('Heading 1σ ≤'))
    heading_tolerance = QDoubleSpinBox(); heading_tolerance.setRange(0.1, 45)
    heading_tolerance.setValue(2); heading_tolerance.setDecimals(1)
    heading_tolerance.setSuffix('°'); heading_tolerance.setToolTip(
        'Planning threshold for predicted heading standard deviation; not a guarantee.')
    accuracy_row.addWidget(heading_tolerance)
    rl.addWidget(accuracy_box)
    filters = QHBoxLayout(); filters.addWidget(QLabel('Show:')); filter_box = QComboBox(); filter_box.addItems(['All routes','Non-tracking only','Hybrid only']); filters.addWidget(filter_box,1); rl.addLayout(filters)
    status = QLabel('Pick a destination to begin.'); status.setWordWrap(True); rl.addWidget(status)
    table = QTableWidget(0,7); table.setHorizontalHeaderLabels(['Route','Time (s)','Track (mm)','Actions','Pos σ (mm)','Heading σ','Cost'])
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows); table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().hide(); table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
    for col in range(1,7): table.horizontalHeader().setSectionResizeMode(col,QHeaderView.ResizeMode.ResizeToContents)
    table.setAlternatingRowColors(True); rl.addWidget(table, 2)
    summary = QLabel('Select a route to preview.'); summary.setWordWrap(True); rl.addWidget(summary)
    codebar = QHBoxLayout(); codebar.addWidget(QLabel('Pybricks preview')); codebar.addStretch(); copy_btn = QPushButton('Copy code'); copy_btn.setEnabled(False); codebar.addWidget(copy_btn); rl.addLayout(codebar)
    editor = QPlainTextEdit(); editor.setReadOnly(True); editor.setStyleSheet('font-family: monospace;'); rl.addWidget(editor,1)
    warning = QLabel('Experimental: nominal footprint and sensor edge checks; no physical feedback or articulated attachments; uncertainty estimates are uncalibrated. Review before physical use.'); warning.setWordWrap(True); layout.addWidget(warning)
    controls = QHBoxLayout(); controls.addStretch(); close = QPushButton('Close'); apply = QPushButton('Apply selected route…'); apply.setEnabled(False); apply.setDefault(False); controls.addWidget(close); controls.addWidget(apply); layout.addLayout(controls)
    choices = []; visible = []; destination = [start.x,start.y]; busy = False
    pixmap = QPixmap.fromImage(canvas.background_image)
    timer = QTimer(dialog); timer.setSingleShot(True); timer.setInterval(350)
    # Exactly one worker per dialog. No Qt/UI objects or QImages enter the worker.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='robot-planner')
    active_future = [None]
    cancel_event = [None]
    pending_replan = [False]
    closed = [False]
    poller = QTimer(dialog); poller.setInterval(40)

    def fit_map():
        view.fitInView(scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def redraw(actions=()):
        scene.clear(); image = scene.addPixmap(pixmap); scene.setSceneRect(image.boundingRect())
        for kind, obstacle in obstacle_items:
            if kind in ("Target zone","Terrain region","Grid / matrix","Colour marker"): continue
            if not movable.isChecked() and kind not in ("Static obstacle","Barrier"): continue
            poly=QPolygonF([QPointF(*p) for p in obstacle.polygon]); pen=QPen(QColor("#ba573f")); pen.setCosmetic(True)
            scene.addPolygon(poly,pen,QBrush(QColor(200,80,50,65)))
        pose = start
        for action in actions:
            nxt = calculate_end_pose(pose,(action,),scale)
            if isinstance(action, TrackToIntersection):
                marker = scene.addSimpleText('★')
                marker.setBrush(QBrush(QColor('#f0a500')))
                marker.setPos(nxt.x-7, nxt.y-17)
                marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            if isinstance(action,LineTrack):
                a=math.radians(pose.heading); f=canvas.robot.sensor_x_mm*scale; r=canvas.robot.sensor_y_mm*scale
                dx=f*math.cos(a)-r*math.sin(a); dy=f*math.sin(a)+r*math.cos(a)
                sensor_pen=QPen(QColor("#d89527")); sensor_pen.setWidthF(2); sensor_pen.setCosmetic(True); sensor_pen.setStyle(Qt.PenStyle.DotLine)
                scene.addLine(pose.x+dx,pose.y+dy,nxt.x+dx,nxt.y+dy,sensor_pen)
            if isinstance(action,(Drive,LineTrack)):
                pen = QPen(QColor('#008f55' if isinstance(action,LineTrack) else '#1676e4')); pen.setWidthF(3.5); pen.setCosmetic(True)
                if isinstance(action,Drive) and action.distance < 0: pen.setStyle(Qt.PenStyle.DashLine)
                scene.addLine(pose.x,pose.y,nxt.x,nxt.y,pen)
            pose = nxt
        for marker_pose in (start,pose) if actions else (start,):
            poly=QPolygonF([QPointF(*p) for p in transform_polygon(footprint,marker_pose,scale)])
            pen=QPen(QColor("#267d59")); pen.setCosmetic(True); scene.addPolygon(poly,pen,QBrush(QColor(55,155,100,45)))
        for px,py,color,name in [(start.x,start.y,'#1676e4','START'),(*destination,'#eb6037','TARGET')]:
            pen = QPen(QColor('white')); pen.setWidthF(2); pen.setCosmetic(True)
            item = scene.addEllipse(px-7,py-7,14,14,pen,QBrush(QColor(color)))
            label = scene.addSimpleText(name); label.setBrush(QBrush(QColor(color))); label.setPos(px+9,py-14)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        # Show arrival orientation, not just the final point.
        if actions:
            a = math.radians(pose.heading); pen = QPen(QColor('#eb6037')); pen.setWidthF(3); pen.setCosmetic(True)
            scene.addLine(pose.x,pose.y,pose.x+22*math.cos(a),pose.y+22*math.sin(a),pen)

    def display(*_):
        idx = table.currentRow()
        if not 0 <= idx < len(visible):
            redraw(); editor.clear(); apply.setEnabled(False); copy_btn.setEnabled(False); summary.setText('No route selected.'); return
        cost, seconds, actions, track, label = visible[idx]
        redraw(actions); editor.setPlainText(to_pybricks(Program(actions)))
        end = calculate_end_pose(start,actions,scale)
        score = score_candidate(start, actions, canvas.robot, scale,
            prefer_line_tracking=preference.isChecked(),
            use_uncertainty=reliability.isChecked(),
            uncertainty_weight_s=reliability_weight.value(),
            position_tolerance_mm=pos_tolerance.value(),
            heading_tolerance_deg=heading_tolerance.value())
        target_note = ('Meets both predicted 1σ thresholds' if score.within_target
                       else 'Exceeds at least one predicted 1σ threshold')
        summary.setText(
            f'{label} · arrival {end.heading:.1f}° · {target_note} '
            f'(position {score.position_sigma_mm:.1f}/{pos_tolerance.value():.1f} mm, '
            f'heading {score.heading_sigma_deg:.2f}/{heading_tolerance.value():.1f}°). '
            f'Cost {score.cost_s:.2f} = time {score.time_s:.2f} '
            f'+ complexity {score.complexity_s:.2f} '
            f'+ uncertainty {score.uncertainty_s:.2f} '
            f'- line bonus {score.line_bonus_s:.2f} s-equivalent.'
            + (' Intersection stop is nominal.' if any(
                isinstance(a, TrackToIntersection) for a in actions) else ''))
        apply.setEnabled(bool(actions)); copy_btn.setEnabled(True)

    def populate(*_):
        mode = filter_box.currentText()
        filtered = [c for c in choices if mode == 'All routes' or (mode == 'Hybrid only') == (c[3] > 0)]
        # Show the best strategy representatives first, rather than many almost
        # identical paths that differ only by a few millimetres or milliseconds.
        leaders, shown, per_label = [], [], {}
        for c in filtered:
            if c[4] not in per_label:
                leaders.append(c)
                per_label[c[4]] = 1
        for c in filtered:
            if c in leaders or per_label.get(c[4],0) >= 3:
                continue
            peers=[p for p in shown+leaders if p[4]==c[4]]
            if any(abs(p[1]-c[1])<0.45 and abs(p[3]-c[3])<85
                   and abs(len(p[2])-len(c[2]))<3 for p in peers):
                continue
            shown.append(c)
            per_label[c[4]] = per_label.get(c[4],0)+1
            if len(shown)>=18: break
        visible[:] = leaders + shown
        table.blockSignals(True); table.setRowCount(len(visible))
        for row, (cost, seconds, actions, track, label) in enumerate(visible):
            unc = predict_route_uncertainty(start, actions).final
            for col, value in enumerate([label, f'{seconds:.2f}',f'{track:.0f}',str(len(actions)),
                                         f'{math.hypot(unc.forward_mm,unc.lateral_mm):.1f}',f'{unc.heading_deg:.2f}°',f'{cost:.2f}']):
                table.setItem(row,col,QTableWidgetItem(value))
        table.clearSelection(); table.setCurrentCell(0,0) if visible else table.setCurrentCell(-1,-1)
        table.blockSignals(False); display()

    def compute_routes(target, snapshot, stop):
        """Executed on the background thread with Python-only snapshots."""
        if stop.is_set():
            raise SearchCancelled()
        blocked = snapshot['blocked']
        checker = (CollisionChecker(
            footprint, blocked, scale, bounds=(0,0,width-1,height-1),
            margin_mm=snapshot['margin']) if snapshot['check'] else None)
        if checker is not None:
            hit = checker.check_pose(start)
            if hit:
                return None, f'Starting footprint violates clearance: {hit.obstacle}.'
        options = dict(
            graph=graph,collision_checker=checker,
            max_pairs=snapshot['budget'],
            prefer_line_tracking=snapshot['preference'],
            use_uncertainty=snapshot['reliability'],
            uncertainty_weight_s=snapshot['reliability_weight'],
            position_tolerance_mm=snapshot['pos_tolerance'],
            heading_tolerance_deg=snapshot['heading_tolerance'],
            sensor_aware=True,line_width_mm=snapshot['line_width'],
            edge_validator=validator if snapshot['raster'] else None,
            search_mode=snapshot['search_mode'],cancel=stop.is_set)
        routes = generate_navigation_alternatives(
            start,target,robot_snapshot,scale,**options)
        return routes, ('Collision checks OFF.' if checker is None else '')

    def start_search():
        if closed[0]:
            return
        if active_future[0] is not None:
            # The current result is obsolete. Request graceful cancellation.
            pending_replan[0] = True
            cancel_event[0].set()
            status.setText('Cancelling obsolete search…')
            return
        timer.stop()
        target=(start.x+x.value()*scale,start.y+y.value()*scale)
        destination[:]=target
        blocked=[o for kind,o in obstacle_items if kind in ('Static obstacle','Barrier')
                 or (movable.isChecked() and kind not in
                     ('Target zone','Terrain region','Grid / matrix','Colour marker'))]
        snapshot=dict(blocked=tuple(blocked),check=check.isChecked(),
                      margin=margin.value(),budget=budget.currentData(),
                      preference=preference.isChecked(),
                      reliability=reliability.isChecked(),
                      reliability_weight=reliability_weight.value(),
                      pos_tolerance=pos_tolerance.value(),
                      heading_tolerance=heading_tolerance.value(),
                      line_width=line_width.value(),raster=raster.isChecked(),
                      search_mode=search_mode.currentData())
        stop=Event(); cancel_event[0]=stop
        active_future[0]=executor.submit(compute_routes,target,snapshot,stop)
        pending_replan[0]=False
        generate.setText('Cancel search')
        apply.setEnabled(False)
        status.setText('Searching routes in background…')
        poller.start()

    def on_generate():
        if active_future[0] is not None:
            cancel_event[0].set()
            pending_replan[0] = False
            status.setText('Cancelling search…')
        else:
            start_search()

    def poll_result():
        future=active_future[0]
        if future is None or not future.done():
            return
        poller.stop()
        active_future[0]=None
        generate.setText('Generate routes')
        cancelled=cancel_event[0].is_set()
        try:
            routes,note=future.result()
        except SearchCancelled:
            routes,note=None,'Search cancelled.'
        except Exception as exc:
            routes,note=None,f'Planning failed: {exc}'
        if pending_replan[0]:
            pending_replan[0]=False
            start_search()
            return
        if cancelled or routes is None:
            status.setText(note if note else 'Search cancelled.')
            return
        choices.clear()
        for label,actions in routes:
            track=sum(abs(a.distance) for a in actions if isinstance(a,LineTrack))
            cost=evaluate_candidate(start,actions,robot_snapshot,scale,
                prefer_line_tracking=preference.isChecked(),
                use_uncertainty=reliability.isChecked(),
                uncertainty_weight_s=reliability_weight.value(),
                position_tolerance_mm=pos_tolerance.value(),
                heading_tolerance_deg=heading_tolerance.value())
            choices.append((cost,estimate_execution_time(actions,robot_snapshot),
                            actions,track,label))
        counts={name:sum(1 for c in choices if c[4]==name) for name in (
            'Forward','Reverse','L-shaped','Detour','Line-augmented',
            'Intersection track','Junction corner','Opportunistic track',
            'Hybrid','Track corner','Shortcut')}
        if choices:
            rank_note=('Experimental uncertainty ranking enabled.'
                       if reliability.isChecked() else
                       'Ranked by time, simplicity and optional line preference.')
            status.setText(' · '.join(f'{n} {name.lower()}' for name,n
                              in counts.items() if n)+'. '+rank_note+' '+note)
        else:
            status.setText('No feasible route found for these constraints. '+note)
        populate()

    def invalidate(*_):
        destination[:]=[start.x+x.value()*scale,start.y+y.value()*scale]
        choices.clear(); populate()
        if active_future[0] is not None:
            cancel_event[0].set()
            pending_replan[0]=auto.isChecked()
            status.setText('Settings changed; cancelling previous search…')
        else:
            status.setText('Destination or search settings changed.')
            if auto.isChecked():
                timer.start()

    def close_worker(*_):
        closed[0]=True
        timer.stop();poller.stop()
        if cancel_event[0] is not None:
            cancel_event[0].set()
        executor.shutdown(wait=False,cancel_futures=True)

    def choose_destination(px,py):
        if 0<=px<width and 0<=py<height:
            x.blockSignals(True); y.blockSignals(True)
            x.setValue((px-start.x)/scale); y.setValue((py-start.y)/scale)
            x.blockSignals(False); y.blockSignals(False); invalidate()

    def commit():
        idx=table.currentRow()
        if not 0<=idx<len(visible) or not visible[idx][2]: return
        if QMessageBox.question(dialog,'Replace editable route?', 'Apply this experimental route and replace the existing waypoints? You can undo the change in the main window.') != QMessageBox.StandardButton.Yes: return
        try:
            window.captureEdit(True); canvas.loadActionProgram(Program(visible[idx][2]),origin_scene=origin,initial_heading=start.heading)
            window.captureEdit(True); window.updatePreviewControls(); dialog.accept()
        except Exception as exc:
            QMessageBox.warning(dialog,'Cannot apply route',str(exc))

    view.destinationClicked.connect(choose_destination); fit.clicked.connect(fit_map)
    x.valueChanged.connect(invalidate); y.valueChanged.connect(invalidate); budget.currentIndexChanged.connect(invalidate)
    auto.toggled.connect(lambda on: invalidate() if on else timer.stop())
    filter_box.currentIndexChanged.connect(populate); table.itemSelectionChanged.connect(display)
    for control in (check,movable,raster,preference,reliability): control.toggled.connect(invalidate)
    for control in (margin,line_width,reliability_weight,pos_tolerance,heading_tolerance): control.valueChanged.connect(invalidate)
    search_mode.currentIndexChanged.connect(invalidate)
    generate.clicked.connect(on_generate); timer.timeout.connect(start_search)
    poller.timeout.connect(poll_result)
    dialog.finished.connect(close_worker)
    apply.clicked.connect(commit); close.clicked.connect(dialog.reject)
    copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(editor.toPlainText()))
    invalidate(); QTimer.singleShot(0,fit_map); dialog.exec()
