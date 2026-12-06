//! Small numeric helpers.

#[must_use]
#[inline]
pub fn mean<T>(list: impl Iterator<Item = T>) -> T
where
    T: Default + std::ops::Add<Output = T> + std::ops::Div<f64, Output = T> + std::iter::Sum<T>,
{
    let (sum, count) = list.fold((T::default(), 0.0), |(sum, count), elem| (sum + elem, count + 1.0));
    if count == 0.0 { T::default() } else { sum / count }
}
