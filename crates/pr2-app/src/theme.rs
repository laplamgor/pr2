use iced::widget::{button, container, progress_bar, slider, text_input};
use iced::{Background, Border, Color, Shadow, Theme, Vector};

// macOS Photos v12 ("Liquid Glass") dark palette
pub const BG_STUDIO: Color = Color::from_rgb(0.05, 0.055, 0.07);
pub const BG_GRID: Color = Color::from_rgb(0.075, 0.08, 0.098);
pub const TEXT_PRIMARY: Color = Color::from_rgb(0.95, 0.96, 0.98);
pub const TEXT_SECONDARY: Color = Color::from_rgb(0.62, 0.65, 0.72);
pub const TEXT_MUTED: Color = Color::from_rgb(0.46, 0.49, 0.56);
pub const ACCENT_BLUE: Color = Color::from_rgb(0.039, 0.518, 1.0); // #0A84FF
pub const ACCENT_BLUE_HOVER: Color = Color::from_rgb(0.18, 0.59, 1.0);
pub const STATUS_GREEN: Color = Color::from_rgb(0.19, 0.82, 0.35);

fn rgba(r: u8, g: u8, b: u8, a: f32) -> Color {
    Color::from_rgba(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a)
}

/// Floating Liquid Glass sidebar / inspector card (16px radius, hairline rim, ambient shadow).
pub fn glass_panel(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(rgba(26, 28, 36, 0.86))),
        border: Border {
            color: rgba(255, 255, 255, 0.11),
            width: 1.0,
            radius: 16.0.into(),
        },
        shadow: Shadow {
            color: rgba(0, 0, 0, 0.48),
            offset: Vector::new(0.0, 10.0),
            blur_radius: 26.0,
        },
        text_color: Some(TEXT_PRIMARY),
        snap: false,
    }
}

/// Floating translucent capsule toolbar pill.
pub fn glass_capsule(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(rgba(30, 32, 42, 0.84))),
        border: Border {
            color: rgba(255, 255, 255, 0.13),
            width: 1.0,
            radius: 999.0.into(),
        },
        shadow: Shadow {
            color: rgba(0, 0, 0, 0.42),
            offset: Vector::new(0.0, 6.0),
            blur_radius: 18.0,
        },
        text_color: Some(TEXT_PRIMARY),
        snap: false,
    }
}

/// Subtle inset card inside inspector / sidebar footer.
pub fn inset_card(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(rgba(255, 255, 255, 0.045))),
        border: Border {
            color: rgba(255, 255, 255, 0.08),
            width: 1.0,
            radius: 12.0.into(),
        },
        text_color: Some(TEXT_PRIMARY),
        ..Default::default()
    }
}

/// Solid dark backdrop for Photos grid / detail lightbox.
pub fn grid_backdrop(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_GRID)),
        text_color: Some(TEXT_PRIMARY),
        ..Default::default()
    }
}

pub fn studio_backdrop(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG_STUDIO)),
        text_color: Some(TEXT_PRIMARY),
        ..Default::default()
    }
}

/// Hairline horizontal divider inside floating panels.
pub fn hairline(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(rgba(255, 255, 255, 0.09))),
        ..Default::default()
    }
}

/// Photos photo card placeholder / rounded frame.
pub fn photo_card(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(rgba(255, 255, 255, 0.04))),
        border: Border {
            color: rgba(255, 255, 255, 0.07),
            width: 1.0,
            radius: 8.0.into(),
        },
        ..Default::default()
    }
}

/// Monochrome Liquid Glass sidebar item (active vs inactive).
pub fn sidebar_item(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme: &Theme, status: button::Status| {
        let bg = if active {
            Some(Background::Color(rgba(255, 255, 255, 0.16)))
        } else {
            match status {
                button::Status::Hovered => Some(Background::Color(rgba(255, 255, 255, 0.07))),
                button::Status::Pressed => Some(Background::Color(rgba(255, 255, 255, 0.11))),
                _ => None,
            }
        };
        button::Style {
            background: bg,
            text_color: if active { Color::WHITE } else { TEXT_PRIMARY },
            border: Border {
                color: if active {
                    rgba(255, 255, 255, 0.12)
                } else {
                    Color::TRANSPARENT
                },
                width: if active { 1.0 } else { 0.0 },
                radius: 9.0.into(),
            },
            ..Default::default()
        }
    }
}

/// Segmented pill button inside a floating glass capsule.
pub fn segment_button(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_theme: &Theme, status: button::Status| {
        let bg = if active {
            Some(Background::Color(rgba(255, 255, 255, 0.22)))
        } else {
            match status {
                button::Status::Hovered => Some(Background::Color(rgba(255, 255, 255, 0.09))),
                button::Status::Pressed => Some(Background::Color(rgba(255, 255, 255, 0.14))),
                _ => None,
            }
        };
        button::Style {
            background: bg,
            text_color: if active { Color::WHITE } else { TEXT_SECONDARY },
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: 999.0.into(),
            },
            ..Default::default()
        }
    }
}

/// Subtle glass button for secondary toolbar & inspector actions.
pub fn glass_button(_theme: &Theme, status: button::Status) -> button::Style {
    let alpha = match status {
        button::Status::Hovered => 0.15,
        button::Status::Pressed => 0.20,
        button::Status::Disabled => 0.04,
        _ => 0.09,
    };
    button::Style {
        background: Some(Background::Color(rgba(255, 255, 255, alpha))),
        text_color: if matches!(status, button::Status::Disabled) {
            TEXT_MUTED
        } else {
            TEXT_PRIMARY
        },
        border: Border {
            color: rgba(255, 255, 255, 0.11),
            width: 1.0,
            radius: 999.0.into(),
        },
        ..Default::default()
    }
}

/// Apple Blue primary pill button ("Set Wallpaper", "Open in 3D Studio").
pub fn accent_button(_theme: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => ACCENT_BLUE_HOVER,
        button::Status::Pressed => Color::from_rgb(0.02, 0.42, 0.88),
        button::Status::Disabled => rgba(10, 132, 255, 0.35),
        _ => ACCENT_BLUE,
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: Color::WHITE,
        border: Border {
            color: rgba(255, 255, 255, 0.22),
            width: 1.0,
            radius: 999.0.into(),
        },
        ..Default::default()
    }
}

/// Tag chip inside Photos Detail Info Inspector.
/// Non-interactive metadata chip (e.g. derived archive year-month tags).
pub fn static_tag_chip(_theme: &Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(rgba(255, 255, 255, 0.08))),
        border: Border {
            color: rgba(255, 255, 255, 0.10),
            width: 1.0,
            radius: 999.0.into(),
        },
        text_color: Some(TEXT_PRIMARY),
        ..Default::default()
    }
}

pub fn tag_chip(_theme: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered => rgba(10, 132, 255, 0.28),
        _ => rgba(255, 255, 255, 0.08),
    };
    button::Style {
        background: Some(Background::Color(bg)),
        text_color: TEXT_PRIMARY,
        border: Border {
            color: rgba(255, 255, 255, 0.10),
            width: 1.0,
            radius: 999.0.into(),
        },
        ..Default::default()
    }
}

/// Flat transparent button wrapping a thumbnail card in the Photos grid.
pub fn card_button(_theme: &Theme, status: button::Status) -> button::Style {
    let border_col = match status {
        button::Status::Hovered => ACCENT_BLUE,
        _ => rgba(255, 255, 255, 0.08),
    };
    button::Style {
        background: Some(Background::Color(rgba(255, 255, 255, 0.03))),
        text_color: TEXT_PRIMARY,
        border: Border {
            color: border_col,
            width: 2.0,
            radius: 8.0.into(),
        },
        ..Default::default()
    }
}

/// Ultra-thin Apple Photos style slider.
pub fn apple_slider(_theme: &Theme, _status: slider::Status) -> slider::Style {
    slider::Style {
        rail: slider::Rail {
            backgrounds: (
                Background::Color(ACCENT_BLUE),
                Background::Color(rgba(255, 255, 255, 0.20)),
            ),
            width: 3.0,
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: 999.0.into(),
            },
        },
        handle: slider::Handle {
            shape: slider::HandleShape::Circle { radius: 6.5 },
            background: Background::Color(Color::WHITE),
            border_width: 0.5,
            border_color: rgba(0, 0, 0, 0.30),
        },
    }
}

/// Sleek Apple Blue glass progress bar for Depth Pro 2 inference & weight downloads.
pub fn apple_progress_bar(_theme: &Theme) -> progress_bar::Style {
    progress_bar::Style {
        background: Background::Color(rgba(255, 255, 255, 0.14)),
        bar: Background::Color(ACCENT_BLUE),
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: 999.0.into(),
        },
    }
}

/// Seamless pill-shaped search input inside a Liquid Glass capsule.
pub fn glass_search_input(_theme: &Theme, status: text_input::Status) -> text_input::Style {
    let (bg, border_color, border_width) = match status {
        text_input::Status::Active | text_input::Status::Disabled => {
            (Color::TRANSPARENT, Color::TRANSPARENT, 0.0)
        }
        text_input::Status::Hovered => (rgba(255, 255, 255, 0.06), Color::TRANSPARENT, 0.0),
        text_input::Status::Focused { .. } => {
            (rgba(255, 255, 255, 0.06), rgba(10, 132, 255, 0.55), 1.0)
        }
    };
    text_input::Style {
        background: Background::Color(bg),
        border: Border {
            color: border_color,
            width: border_width,
            radius: 999.0.into(),
        },
        icon: TEXT_MUTED,
        placeholder: TEXT_MUTED,
        value: TEXT_PRIMARY,
        selection: rgba(10, 132, 255, 0.40),
    }
}
