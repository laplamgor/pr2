use crate::theme;
use iced::widget::canvas::{self, Canvas, Frame, Geometry, LineCap, LineJoin, Path, Stroke};
use iced::{Color, Element, Length, Point, Rectangle, Renderer, Size, Theme, mouse};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarIcon {
    Studio,
    Favorites,
    RecentlyViewed,
    WallpaperHistory,
    SmartAlbum,
    Settings,
}

struct IconCanvas {
    icon: SidebarIcon,
    color: Color,
}

impl<M> canvas::Program<M> for IconCanvas {
    type State = ();

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let s = bounds.width.min(bounds.height);
        let p = |x: f32, y: f32| Point::new(x * s, y * s);
        let stroke = Stroke::default()
            .with_color(self.color)
            .with_width(1.35)
            .with_line_cap(LineCap::Round)
            .with_line_join(LineJoin::Round);

        match self.icon {
            SidebarIcon::Studio => {
                // Isometric 3D cube
                let outline = Path::new(|b| {
                    b.move_to(p(0.50, 0.12));
                    b.line_to(p(0.84, 0.31));
                    b.line_to(p(0.84, 0.69));
                    b.line_to(p(0.50, 0.88));
                    b.line_to(p(0.16, 0.69));
                    b.line_to(p(0.16, 0.31));
                    b.close();
                });
                let inner = Path::new(|b| {
                    b.move_to(p(0.16, 0.31));
                    b.line_to(p(0.50, 0.50));
                    b.line_to(p(0.84, 0.31));
                    b.move_to(p(0.50, 0.50));
                    b.line_to(p(0.50, 0.88));
                });
                frame.stroke(&outline, stroke);
                frame.stroke(&inner, stroke);
            }
            SidebarIcon::Favorites => {
                // Clean outline heart
                let heart = Path::new(|b| {
                    b.move_to(p(0.50, 0.82));
                    b.bezier_curve_to(p(0.14, 0.60), p(0.10, 0.30), p(0.30, 0.20));
                    b.bezier_curve_to(p(0.41, 0.15), p(0.48, 0.23), p(0.50, 0.31));
                    b.bezier_curve_to(p(0.52, 0.23), p(0.59, 0.15), p(0.70, 0.20));
                    b.bezier_curve_to(p(0.90, 0.30), p(0.86, 0.60), p(0.50, 0.82));
                    b.close();
                });
                frame.stroke(&heart, stroke);
            }
            SidebarIcon::RecentlyViewed => {
                // Minimal clock circle + hands
                let circle = Path::circle(p(0.50, 0.50), s * 0.36);
                let hands = Path::new(|b| {
                    b.move_to(p(0.50, 0.30));
                    b.line_to(p(0.50, 0.52));
                    b.line_to(p(0.65, 0.60));
                });
                frame.stroke(&circle, stroke);
                frame.stroke(&hands, stroke);
            }
            SidebarIcon::WallpaperHistory => {
                // Stacked photo layers
                let front = Path::rounded_rectangle(
                    p(0.16, 0.30),
                    Size::new(s * 0.58, s * 0.50),
                    2.0.into(),
                );
                let back = Path::new(|b| {
                    b.move_to(p(0.28, 0.30));
                    b.line_to(p(0.28, 0.20));
                    b.line_to(p(0.84, 0.20));
                    b.line_to(p(0.84, 0.68));
                    b.line_to(p(0.74, 0.68));
                });
                let mountain = Path::new(|b| {
                    b.move_to(p(0.24, 0.70));
                    b.line_to(p(0.38, 0.52));
                    b.line_to(p(0.50, 0.64));
                    b.line_to(p(0.60, 0.55));
                    b.line_to(p(0.68, 0.70));
                });
                frame.stroke(&front, stroke);
                frame.stroke(&back, stroke);
                frame.stroke(&mountain, stroke);
            }
            SidebarIcon::SmartAlbum => {
                // 4-point sparkle star
                let star = Path::new(|b| {
                    b.move_to(p(0.50, 0.14));
                    b.quadratic_curve_to(p(0.54, 0.46), p(0.86, 0.50));
                    b.quadratic_curve_to(p(0.54, 0.54), p(0.50, 0.86));
                    b.quadratic_curve_to(p(0.46, 0.54), p(0.14, 0.50));
                    b.quadratic_curve_to(p(0.46, 0.46), p(0.50, 0.14));
                    b.close();
                });
                frame.stroke(&star, stroke);
            }
            SidebarIcon::Settings => {
                // Three horizontal slider tracks with knobs
                let lines = Path::new(|b| {
                    b.move_to(p(0.16, 0.26));
                    b.line_to(p(0.30, 0.26));
                    b.move_to(p(0.50, 0.26));
                    b.line_to(p(0.84, 0.26));

                    b.move_to(p(0.16, 0.50));
                    b.line_to(p(0.52, 0.50));
                    b.move_to(p(0.72, 0.50));
                    b.line_to(p(0.84, 0.50));

                    b.move_to(p(0.16, 0.74));
                    b.line_to(p(0.34, 0.74));
                    b.move_to(p(0.54, 0.74));
                    b.line_to(p(0.84, 0.74));
                });
                frame.stroke(&lines, stroke);
                frame.stroke(&Path::circle(p(0.40, 0.26), s * 0.095), stroke);
                frame.stroke(&Path::circle(p(0.62, 0.50), s * 0.095), stroke);
                frame.stroke(&Path::circle(p(0.44, 0.74), s * 0.095), stroke);
            }
        }

        vec![frame.into_geometry()]
    }
}

pub fn sidebar_icon<'a, M: 'a>(icon: SidebarIcon, active: bool) -> Element<'a, M> {
    let color = if active {
        Color::WHITE
    } else {
        theme::TEXT_SECONDARY
    };
    Canvas::new(IconCanvas { icon, color })
        .width(Length::Fixed(15.0))
        .height(Length::Fixed(15.0))
        .into()
}
