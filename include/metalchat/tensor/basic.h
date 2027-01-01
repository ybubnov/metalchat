// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <format>
#include <random>
#include <span>
#include <typeinfo>
#include <utility>

#include <metalchat/accelerator.h>
#include <metalchat/allocator.h>
#include <metalchat/container.h>
#include <metalchat/tensor/accessor.h>
#include <metalchat/tensor/concept.h>
#include <metalchat/tensor/indexing.h>
#include <metalchat/tensor/iterator.h>


namespace metalchat {


/// The abstract class interface to an unbounded set of classes encapsulating tensors.
///
/// The primary usage of the classes derived from \ref basic_tensor are using them in
/// \ref nn::basic_layer parameters. For example, you can construct a multi-layer model and
/// access it's parameters through a unified interface.
class basic_tensor {
public:
    /// Returns type information about tensor elements data type.
    virtual const std::type_info&
    dtype() const = 0;

    /// Returns a constant byte-aligned pointer to the underlying data.
    virtual const void*
    data() const = 0;

    /// Returns a byte-aligned pointer to the underlying data.
    virtual void*
    data() = 0;

    /// Returns a pointer to the underlying data container of the tensor.
    virtual std::shared_ptr<basic_container>
    container_ptr() const = 0;

    virtual void
    set_container(const std::shared_ptr<basic_container>&) = 0;

    /// Returns the number of dimension of the tensor.
    virtual std::size_t
    dimensions() const = 0;

    /// Returns the size of the specified tensor dimension.
    ///
    /// \param dim the dimension for which to retrieve the size.
    virtual std::size_t
    size(std::size_t dim) const = 0;

    /// Sets the size at the specified tensor dimension.
    ///
    /// \param dim the target dimension.
    /// \param size the size to set.
    virtual void
    set_size(std::size_t dim, std::size_t size) = 0;

    /// Returns the sizes of the tensor.
    virtual const std::span<std::size_t>
    sizes() const = 0;

    /// Returns the stride at the specified tensor dimension.
    ///
    /// \param dim the dimension for which to retrieve the stride.
    virtual std::size_t
    stride(std::size_t dim) const = 0;

    /// Sets the stride at the specified tensor dimension.
    ///
    /// \param dim the target dimension.
    /// \param stride the stride to set.
    virtual void
    set_stride(std::size_t dim, std::size_t stride) = 0;

    /// Returns strides of the tensor.
    virtual const std::span<std::size_t>
    strides() const = 0;

    /// Returns the container offset of the specified tensor dimension.
    ///
    /// \param dim the dimension for which to retrieve the offset.
    virtual std::size_t
    offset(std::size_t dim) const = 0;

    /// Sets the offset at the specified tensor dimension.
    ///
    /// \param dim the target dimension.
    /// \param offset the offset to set.
    virtual void
    set_offset(std::size_t dim, std::size_t offset) = 0;

    /// Returns the offsets of the tensor container.
    virtual const std::span<std::size_t>
    offsets() const = 0;

    /// Returns the total number of elements in the tensor.
    virtual std::size_t
    numel() const = 0;

    /// The tensor destructor.
    virtual ~basic_tensor() {}

protected:
    void
    deduce_view_sizes(const int* begin, std::size_t count, std::size_t* result) const;

    void
    deduce_view_strides(const std::size_t* sizes, std::size_t count, std::size_t* strides) const;
};


namespace detail {


template <typename T>
std::size_t
largest_nested_size(std::initializer_list<std::initializer_list<T>> data)
{
    auto it = std::max_element(data.begin(), data.end(), [](auto a, auto b) {
        return a.size() < b.size();
    });
    return it->size();
}


} // namespace detail


/// A multi-dimensional matrix containing elements of a single data type.
///
/// \tparam T data type of the tensor elements (float, int, etc.).
/// \tparam N dimensionality of the tensor.
/// \tparam Container a particular implementation of the storage for the tensor elements.
///
/// A tensor can be constructed from the `std::initializer_list` or by copying data from
/// the various sources (see various tensor constructs below);
///
/// ```cpp
/// auto T = tensor({{1.0f, -1.0f}, {1.0f, -1.0f}});
/// std::cout << T << std::endl;
/// // out:
/// // [[1.0 -1.0],
/// //  [1.0 -1.0]], sizes=(2, 2)
/// ```
///
/// \warning Depending on the selected tensor constructor and allocator, tensor could copy data.
///
/// A tensor of specific data type can be constructed by specified a concrete tensor type with
/// a template parameter `T` and/or \ref allocator , \ref memory_container, or
/// \ref hardware_accelerator, or tensor creation operation:
/// ```cpp
/// auto T = zeros<int32_t>({2, 4});
/// std::cout << T << std::endl;
/// // out:
/// // [[0, 0, 0, 0],
/// //  [0, 0, 0, 0]], sizes=(2, 4)
///
/// auto I = full<float>({2, 4}, 1.0f, hardware_accelerator());
/// std::cout << I << std::endl;
/// // out:
/// // [[1.0, 1.0, 1.0, 1.0],
/// //  [1.0, 1.0, 1.0, 1.0]], sizes=(2, 4)
/// ```
///
/// For more information about building tensors, see
/// \verbatim embed:rst:inline :doc:`create` \endverbatim documentation.
template <typename T, std::size_t N, contiguous_container Container = random_memory_container<T>>
class tensor : public basic_tensor {
public:
    using tensor_type = tensor<T, N, Container>;

    /// Alias of the tensor type.
    using value_type = T;

    /// Pointer to the tensor type.
    using pointer_type = T*;

    /// Container type storing the data of the tensor.
    using container_type = Container;

    /// Pointer to the container type storing the data of the tensor.
    using container_pointer = std::shared_ptr<container_type>;

    using container_traits = container_traits<container_type>;

    /// Contiguous iterator of the tensor data.
    using iterator = tensor_iterator<T, N>;

    /// Contiguous constant iterator of the tensor data.
    using const_iterator = const iterator;

    /// A tensor accessor type.
    using accessor_type = tensor_accessor;

    /// Constructs an empty tensor (zero size and empty data).
    ///
    /// This constructor does not allocate a container, therefore direct access to data
    /// using \ref tensor::data_ptr is invalid.
    tensor()
    : _M_data(nullptr),
      _M_access(N, random_memory_allocator<std::size_t>())
    {}

    /// The move constructor. Constructs a tensor with the contents of `other`.
    tensor(tensor&& other) noexcept = default;

    /// The copy constructor. Constructs a tensor with the contents of `other`.
    tensor(const tensor& other) noexcept = default;

    /// Constructs a new tensor with a scalar value. By default, method is using a \ref
    /// scalar_memory_allocator, but an arbitrary typed allocator could be used.
    ///
    /// \param value the value to initialize a tensor with.
    /// \param alloc allocator to use for all memory allocations of this container.
    ///
    /// ```cpp
    /// auto T = tensor<float, 0, scalar_memory_container<float>>(3.0f);
    /// // Same as:
    /// auto S = scalar<float>(3.0f);
    /// ```
    template <allocator_t<T> Allocator = scalar_memory_allocator<T>>
    tensor(const T& value, Allocator alloc = Allocator())
    : _M_data(alloc.allocate(1)),
      _M_access(1, scalar_memory_allocator<std::size_t>())
    {
        *data_ptr() = value;
    }

    /// Constructs a new 1-dimensional tensor and initializes it with the given values.
    ///
    /// \param data initial data of the tensor.
    ///
    /// ```cpp
    /// auto T = tensor({1.0f, 2.0f, 3.0f, 4.0f});
    /// ```
    tensor(std::initializer_list<T> data) requires(N == 1)
    : tensor({data.size()}, random_memory_allocator<T>())
    {
        std::copy(data.begin(), data.end(), data_ptr());
    }

    /// Constructs a new 2-dimensional tensor and initializes it with the given values.
    ///
    /// Method creates a tensor with dimensions that fill all specified values, missing values
    /// are filled with `T()`.
    ///
    /// \param data initial data of the tensor.
    ///
    /// ```cpp
    /// auto T = tensor({{1.0f, 2.0f, 3.0f}, {3.0f, 4.0f}});
    /// std::cout << T << std::endl;
    /// // out:
    /// // [[1.0, 2.0, 3.0],
    /// //  [3.0, 4.0, 0.0]], sizes=(2, 3)
    /// ```
    tensor(std::initializer_list<std::initializer_list<T>> data) requires(N == 2)
    : tensor({data.size(), detail::largest_nested_size(data)}, random_memory_allocator<T>())
    {
        auto elements = std::data(data);

        for (std::size_t i = 0; i < size(0); i++) {
            auto elements_i = std::data(elements[i]);

            for (std::size_t j = 0; j < size(1); j++) {
                if (j < elements[i].size()) {
                    value_select(i, j) = elements_i[j];
                } else {
                    value_select(i, j) = T();
                }
            }
        }
    }

    /// Constructs a new empty tensor with the sizes specified by iterators [`first`, `last`).
    ///
    /// The distance `std::distance(first, last)` between iterators should be equal to the
    /// tensor dimensionality `N`.
    ///
    /// \param first, last the pair of iterators defining the range of dimensions of the tensor
    ///     to copy from.
    /// \param alloc allocator to use for all memory allocations of this container.
    ///
    /// ```cpp
    /// auto sizes = std::vector({4, 3, 6, 7});
    /// auto T = tensor<float, 4>(sizes.begin(), sizes.end(), random_memory_allocator<float>());
    /// ```
    template <std::forward_iterator ForwardIt, allocator_t<T> Allocator> requires(N > 0)
    tensor(ForwardIt first, ForwardIt last, Allocator alloc)
    : _M_access(first, last, random_memory_allocator<std::size_t>())
    {
        _M_data = alloc.allocate(numel());
    }

    /// Constructs a new tensor with the size defined by the contents of the range first, last.
    ///
    /// The distance `std::distance(first, last)` between iterators should be equal to the
    /// tensor dimensionality `N`.
    ///
    /// The  tensor container is initialized with the contents pointed by `data`, therefore the
    /// underlying storage should be a contiguously allocated memory. Depending on the specified
    /// allocator, data could be copied, or used transparently as is.
    ///
    /// \param first, last the pair of iterators defining the range of dimensions of the tensor
    ///     to copy from.
    /// \param data the contents that will be used as data for the tensor.
    /// \param alloc allocator to use for all memory allocations of this container.
    ///
    /// ```cpp
    /// auto sizes = std::vector<std::size_t>({10, 2, 5});
    /// auto contents = std::vector<float>(100, 4.0f);
    ///
    /// auto T = tensor(sizes.begin(), sizes.end(), contents.data());
    /// ```
    template <
        std::forward_iterator ForwardIt,
        allocator_t<T> Allocator = random_memory_allocator<T>>
    tensor(ForwardIt first, ForwardIt last, value_type* data, Allocator alloc = Allocator())
    : _M_access(first, last, random_memory_allocator<std::size_t>())
    {
        _M_data = alloc.allocate(data, numel());
    }

    /// Constructs a new tensor with the sizes specified by iterators [`first`, `last`), and
    /// with contents of the specified container `data`.
    ///
    /// The distance `std::distance(first, last)` between iterators should be equal to the
    /// tensor dimensionality `N`.
    ///
    /// \param first, last the pair of iterators defining the range of dimensions of the tensor
    ///     to copy from.
    /// \param data initial data of the tensor.
    ///
    /// ```cpp
    /// auto sizes = std::vector<std::size_t>({4, 5});
    ///
    /// auto alloc = random_memory_allocator<float>();
    /// auto container_ptr = alloc.allocate(20);
    ///
    /// auto T = tensor<float>(sizes.begin(), sizes.end(), container_ptr);
    /// ```
    template <std::forward_iterator ForwardIt>
    tensor(ForwardIt first, ForwardIt last, const container_pointer& data)
    : _M_access(first, last, random_memory_allocator<std::size_t>())
    {
        _M_data = data;
    }

    /// Constructs an empty tensor of the specified size with uninitialized container allocated
    /// with the given allocator.
    ///
    /// \param sizes a sequence of unsigned integers defining the shape of the tensor.
    /// \param alloc allocator to use for all memory allocations of this container.
    ///
    /// ```cpp
    /// auto sizes = std::vector<std::size_t>({4, 5});
    /// auto alloc = std::random_memory_allocator<float>();
    ///
    /// auto T = tensor<float>(std::span<std::size_t, 2>(sizes.begin(), 2), alloc);
    /// ```
    template <allocator_t<T> Allocator = random_memory_allocator<T>>
    tensor(const std::span<std::size_t, N> sizes, Allocator alloc = Allocator())
    : tensor(sizes.begin(), sizes.end(), alloc)
    {}

    /// Constructs a new tensor with the specified sizes with contents of the specified container
    /// `data`. The constructor does not validate that all elements of the tensor are within the
    /// specified container.
    ///
    /// \param sizes a sequence of unsigned integers defining the shape of the tensor.
    /// \param data initial data of the tensor.
    ///
    /// ```cpp
    /// auto sizes = std::vector<std::size_t>({4, 5});
    ///
    /// auto alloc = random_memory_allocator<float>();
    /// auto container_ptr = alloc.allocate(20);
    ///
    /// auto T = tensor<float>(std::span<std::size_t, 2>(sizes.begin(), 2), container_ptr);
    /// ```
    tensor(const std::span<std::size_t, N> sizes, const container_pointer& data)
    : tensor(sizes.begin(), sizes.end(), data)
    {}

    /// Constructs an empty tensor with the uninitialized contents of the specified size.
    ///
    /// \param sizes a sequence of unsigned integers defining the shape of the tensor.
    /// \param alloc allocator to use for all memory allocations of this container.
    ///
    /// ```cpp
    /// auto alloc = random_memory_allocator<float>();
    /// auto T = tensor<float>({3, 4, 5}, alloc);
    /// ```
    template <allocator_t<T> Allocator = random_memory_allocator<T>>
    tensor(std::size_t (&&sizes)[N], Allocator alloc = Allocator())
    : tensor(std::span<std::size_t, N>(sizes, N), alloc)
    {}

    /// Constructs a new tensor with contents of the specified container `data`. The constructor
    /// does not validate that all elements of the tensor are within the container.
    ///
    /// \param sizes a sequence of unsigned integers defining the shape of the tensor.
    /// \param data initial data of the tensor.
    ///
    /// ```cpp
    /// auto alloc = random_memory_allocator<float>();
    /// auto container_ptr = alloc.allocate(120);
    ///
    /// auto T = tensor<float>({1, 2, 3, 4, 5}, container_ptr);
    /// ```
    tensor(std::size_t (&&sizes)[N], const container_pointer& data)
    : tensor(std::span<std::size_t, N>(sizes, N), data)
    {}


    /// Constructs a new tensor with the layout specified by accessor and contents specified in
    /// a container `data`. The constructor does not validate that all elements of the tensors
    /// are within the container.
    ///
    /// \param access a tensor accessor defining the layout of data in the container.
    /// \param data initial data of the tensor.
    ///
    /// ```cpp
    /// auto alloc = random_memory_allocator<float>();
    /// auto container_ptr = alloc.allocate(120);
    ///
    /// auto accessor = tensor_accessor({3, 4, 10});
    /// auto T = tensor<float>(accessor, container_ptr);
    /// ```
    tensor(const accessor_type& access, const container_pointer& data)
    : _M_access(access),
      _M_data(data)
    {}

    /// Returns type information about tensor elements data type.
    const std::type_info&
    dtype() const
    {
        return typeid(value_type);
    }

    /// Returns the number of dimension of the tensor. This is a const expression.
    ///
    /// See also \ref tensor::dimensions.
    static constexpr std::size_t
    dim()
    {
        return N;
    }

    /// Returns the number of dimension of the tensor.
    std::size_t
    dimensions() const
    {
        return dim();
    }

    /// Returns a constant byte-aligned pointer to the first element of the tensor.
    const void*
    data() const
    {
        return data_ptr();
    }

    /// Returns a byte-aligned pointer to the underlying data.
    void*
    data()
    {
        return data_ptr();
    }

    /// Returns a pointer to the first element of the tensor.
    pointer_type
    data_ptr() noexcept
    {
        return const_cast<tensor const&>(*this).data_ptr();
    }

    /// Returns a pointer to the first element of the tensor.
    const pointer_type
    data_ptr() const noexcept
    {
        if (!_M_data) {
            return nullptr;
        }
        return _M_data->data();
    }

    /// Returns the stride of the specified tensor dimension.
    ///
    /// \param dim the dimension for which to retrieve the stride.
    ///
    /// ```cpp
    /// auto T = empty<float>({2, 5});
    /// std::cout << T.stride(0) << std::endl;
    /// // out: 5
    /// std::cout << T.stride(1) << std::endl;
    /// // out: 1
    /// ```
    ///
    /// See also \ref tensor::strides.
    std::size_t
    stride(std::size_t dim) const
    {
        return _M_access.stride(dim);
    }

    /// Sets the stride at the specified tensor dimension.
    ///
    /// \param dim the target dimension.
    /// \param stride the stride to set.
    void
    set_stride(std::size_t dim, std::size_t stride)
    {
        _M_access.set_stride(dim, stride);
    }

    /// Returns strides of the tensor.
    ///
    /// ```cpp
    /// auto T = empty<float>({2, 5});
    /// std::cout << T.strides() << std::endl;
    /// // out: 5, 1
    /// ```
    ///
    /// See also \ref tensor::stride.
    const std::span<std::size_t>
    strides() const noexcept
    {
        return std::span<std::size_t, N>(_M_access.strides()->data(), N);
    }

    /// Returns the size of the specified tensor dimension.
    ///
    /// \param dim the dimension for which to retrieve the size.
    ///
    /// ```cpp
    /// auto T = empty<float>({3, 4, 5});
    /// std::cout << T.size(1) << std::endl;
    /// // out: 4
    /// ```
    std::size_t
    size(std::size_t dim) const
    {
        return _M_access.size(dim);
    }

    /// Sets the size at the specified tensor dimension.
    ///
    /// \param dim the target dimension.
    /// \param size the size to set.
    void
    set_size(std::size_t dim, std::size_t size)
    {
        _M_access.set_size(dim, size);
    }

    /// Returns the sizes of the tensor.
    ///
    /// ```cpp
    /// auto T = empty<float>({3, 4, 5});
    /// std::cout << T.sizes() << std::endl;
    /// // out: 3, 4, 5
    /// ```
    ///
    /// See also \ref tensor::shape.
    const std::span<std::size_t>
    sizes() const noexcept
    {
        return std::span<std::size_t, N>(_M_access.sizes()->data(), N);
    }

    /// Returns the sizes of the tensor. Unlike \ref tensor::sizes method, this method returns
    /// a span with the fixed extent.
    ///
    /// See also \ref tensor::sizes.
    const std::span<std::size_t, N>
    shape() const noexcept
    {
        return std::span<std::size_t, N>(_M_access.sizes()->data(), N);
    }

    /// Returns the container offset of the specified tensor dimension. The offset is always in
    /// units of \ref value_type.
    ///
    /// \param dim the dimension for which to retrieve the offset.
    ///
    /// ```cpp
    /// auto T = empty<float>({3, 4, 5});
    /// auto S = T[slice(), slice(1, 3), slice()];
    /// std::cout << S.offset(1) << std::endl;
    /// // out: 1
    /// ```
    std::size_t
    offset(std::size_t dim) const
    {
        return _M_access.offset(dim);
    }

    /// Sets the offset at the specified tensor dimension.
    ///
    /// \param dim the target dimension.
    /// \param offset the offset to set.
    void
    set_offset(std::size_t dim, std::size_t offset)
    {
        _M_access.set_offset(dim, offset);
    }

    /// Returns the offsets of the tensor container.
    ///
    /// ```cpp
    /// auto T = empty<float>({3, 4, 5});
    /// std::cout << T.offsets() << std::endl;
    /// // out: 0, 0, 0
    /// auto S = T[slice(1, 2), slice(2, 3), slice(2, 4)];
    /// std::cout << T.offsets() << std::endl;
    /// // out: 1, 2, 2
    /// ```
    const std::span<std::size_t>
    offsets() const noexcept
    {
        return std::span<std::size_t, N>(_M_access.offsets()->data(), N);
    }

    bool
    is_contiguous() const
    {
#pragma clang loop unroll(full)
        for (size_t i = 0; i < N; i++) {
            if (offset(i) != 0) {
                return false;
            }
        }
        return true;
    }

    /// Returns the total number of elements in the tensor.
    ///
    /// ```cpp
    /// auto T = rand<float>({1, 2, 3, 4, 5});
    /// std::cout << T.numel() << std::endl;
    /// // out: 120
    /// ```
    std::size_t
    numel() const
    {
        std::size_t n = 1;
#pragma clang loop unroll(full)
        for (std::size_t i = 0; i < N; i++) {
            n *= size(i);
        }
        return n;
    }

    const accessor_type&
    accessor() const
    {
        return _M_access;
    }

    accessor_type&
    accessor()
    {
        return _M_access;
    }

    /// Returns a reference to the underlying \ref contiguous_container of the tensor.
    container_type&
    container() const
    {
        if (!_M_data) {
            throw std::logic_error("tensor::container: empty container cannot be accessed");
        }
        return *_M_data;
    }

    /// Returns a pointer to the underlying \ref contiguous_container of the tensor.
    std::shared_ptr<basic_container>
    container_ptr() const
    {
        return _M_data;
    }

    void
    set_container(const std::shared_ptr<basic_container>& ptr)
    {
        container_pointer data = std::dynamic_pointer_cast<container_type>(ptr);
        if (!data) {
            throw std::runtime_error(
                "tensor::set_container: failed to cast container implementation"
            );
        }
        _M_data = data;
    }

    /// Returns tensor's offset in the underlying storage in terms of number of storage elements
    /// (not bytes).
    ///
    /// ```cpp
    /// auto T = zeros<int32_t>({5});
    /// std::cout << T[slice(3), slice()].container_offset() << std::endl;
    /// // out: 3
    /// ```
    std::size_t
    container_offset() const
    {
        std::size_t off = 0;
        for (std::size_t dim = 0; dim < N; dim++) {
            off += offset(dim);
        }
        return off;
    }

    /// Returns a tensor layout structure comprised of sizes, strides, and offsets.
    tensor_layout<N>
    layout() const
    {
        tensor_layout<N> layout;
        std::copy_n(_M_access.sizes()->data(), N, layout.sizes);
        std::copy_n(_M_access.strides()->data(), N, layout.strides);
        std::copy_n(_M_access.offsets()->data(), N, layout.offsets);
        return layout;
    }

    /// Returns an iterator to the first element of a tensor.
    ///
    /// ```cpp
    /// #include <algorithm>
    ///
    /// auto T = rand<float>({4, 5, 6});
    ///
    /// // Print tensor values.
    /// std::for_each(T.begin(), T.end(), [](const float v) { std::cout << v << " "; });
    /// std::cout << std::endl;
    ///
    /// // Sum all values.
    /// std::cout << "Sum of T:"
    ///           << std::accumulate(T.begin(), T.end(), 0.0f) << std::endl;
    /// ```
    iterator
    begin()
    {
        return iterator(*this);
    }

    /// Returns an constant iterator to the first element of a tensor.
    const_iterator
    begin() const
    {
        return const_iterator(*this);
    }

    /// Returns an iterator past the last element of a tensor.
    iterator
    end()
    {
        return iterator(*this, numel());
    }

    /// Returns a constant iterator past the last element of a tensor.
    const_iterator
    end() const
    {
        return const_iterator(*this, numel());
    }

    auto
    at(std::size_t i) const
    {
        if (auto size0 = size(0); i >= size0) {
            throw std::out_of_range(std::format(
                "tensor::at: index {} at dimension 0 is out of tensor size {}", i, size0
            ));
        }

        auto offset_bytes = (stride(0) * i + offset(0)) * sizeof(T);
        auto container_ptr = container_traits::offset(_M_data, offset_bytes);
        auto accessor = _M_access.squeeze();

        using tensor_t = change_tensor_dimensions_t<tensor_type, N - 1>;
        return tensor_t(accessor, container_ptr);
    }

    auto
    at(std::size_t i)
    {
        return const_cast<tensor const&>(*this).at(i);
    }

    /// Return a tensor minor from the current tensor. The returned tensor and input tensor share
    /// the same underlying container.
    ///
    /// \param slices the slices of the tensor minor.
    ///
    /// ```cpp
    /// auto T = rand<float>({3, 4});
    /// const auto M = T[slice(0, 1), slice(1, 3)];
    /// ```
    template <convertible_to_slice... SliceTypes>
    tensor
    index_select(const SliceTypes&... slices) requires(sizeof...(slices) == N)
    {
        return const_cast<tensor const&>(*this).index_select(slices...);
    }

    /// Return a constant tensor minor from the current tensor. The returned tensor and input
    /// tensor share the same underlying container.
    ///
    /// \param slices the slices of the tensor minor.
    ///
    /// See also \ref tensor::index_select.
    template <convertible_to_slice... SliceTypes>
    const tensor
    index_select(const SliceTypes&... slices) const requires(sizeof...(slices) == N)
    {
        tensor t(_M_data);
        std::size_t dim = 0;

        ([&] {
            auto s = slice(slices);
            auto stop = std::min(s.stop.value_or(size(dim)), size(dim));
            auto start = std::min(s.start.value_or(0), stop);

            t.set_size(dim, stop - start);
            t.set_stride(dim, stride(dim));
            t.set_offset(dim, offset(dim) + start * t.stride(dim));
            dim++;
        }(), ...);

        return t;
    }

    /// Returns a reference to the `indices`-th element of the tensor. The returned tensor and
    /// input tensor share the same underlying container.
    ///
    /// \param indices the indices of the element to access.
    ///
    /// ```cpp
    /// auto T = rand<float>({3, 4});
    /// std::cout << T.value_select(0, 2) << std::endl;
    /// ```
    ///
    /// See also \ref tensor::operator[]
    template <convertible_to_index... IndexTypes>
    value_type&
    value_select(const IndexTypes&... indices) requires(sizeof...(indices) == N)
    {
        return const_cast<T&>(const_cast<tensor const&>(*this).value_select(indices...));
    }

    /// Return a constant reference to the `indices`-th element of the tensor. The returned tensor
    /// and input tensor shared the same underlying container.
    ///
    /// \param indices the indices of the element to access.
    ///
    /// See also \ref tensor::value_select.
    template <convertible_to_index... IndexTypes>
    const value_type&
    value_select(const IndexTypes&... indices) const requires(sizeof...(indices) == N)
    {
        std::size_t ptr_offset = 0;
        std::size_t dim = 0;

        ([&] {
            auto i = static_cast<std::size_t>(indices);
            if (auto size_d = size(dim); i >= size_d) {
                throw std::out_of_range(std::format(
                    "tensor::value_select index {} for dimension {} is outside of range {}", i, dim,
                    size_d
                ));
            }

            ptr_offset += stride(dim) * i + offset(dim);
            dim++;
        }(), ...);

        return *(data_ptr() + ptr_offset);
    }

    /// Return a new tensor that is a narrowed version of the current tensor. The returned
    /// tensor and input tensor share the same underlying container.
    ///
    /// \param dim the dimension along which to narrow.
    /// \param start index of the element to start the narrowed dimension from.
    /// \param length length of the narrowed dimension.
    ///
    /// ```cpp
    /// auto T = rand<float>({3, 3});
    /// std::cout << T.narrow(0, 0, 2).sizes() << std::endl;
    /// // out: 2, 3
    /// ```
    tensor
    narrow(std::size_t dim, std::size_t start, std::size_t length) const
    {
        tensor t(_M_data);
#pragma clang loop unroll(full)
        for (std::size_t i = 0; i < N; i++) {
            t.set_size(i, size(i));
            t.set_stride(i, stride(i));
            t.set_offset(i, offset(i));
        }
        t.set_offset(dim, t.offset(dim) + t.stride(dim) * start);
        t.set_size(dim, length);
        return t;
    }

    /// The copy assignment operator. The method expects that all tensor sizes match.
    ///
    /// \param other the tensor to copy data from.
    ///
    /// \note This operator copies the data elementwise using \ref tensor_iterator, without using
    /// acceleration kernels, therefore performance of this method is suboptimal. Consider using
    /// \ref kernel::clone for Metal-accelerated tensor copying.
    ///
    /// ```cpp
    /// auto T = rand<float>({10, 10});
    /// auto M = zeros<float>({2, 2});
    ///
    /// T[slice(2, 4), slice(2, 4)] = M;
    /// ```
    tensor&
    operator=(const tensor& other)
    {
        if (this == &other) {
            return *this;
        }

        for (std::size_t i = 0; i < N; i++) {
            assert(other.size(i) == this->size(i));
        }
        std::copy(other.begin(), other.end(), begin());
        return *this;
    }

    /// The move assignment operator.
    tensor&
    operator=(tensor&& other) = default;

    /// Returns a reference to the `indices`-th element of the tensor.
    ///
    /// \param indices the indices of the element to access.
    ///
    /// ```cpp
    /// auto T = rand<float>({3, 4});
    /// std::cout << T[0, 2] << std::endl;
    /// ```
    template <convertible_to_index... IndexTypes>
    value_type&
    operator[](const IndexTypes&... indices) requires(sizeof...(indices) == N)
    {
        return value_select(indices...);
    }

    /// Returns a constant reference to the `indices`-th element of the tensor.
    template <convertible_to_index... IndexTypes>
    const value_type&
    operator[](const IndexTypes&... indices) const requires(sizeof...(indices) == N)
    {
        return value_select(indices...);
    }

    /// Returns a constant slice of a tensor.
    ///
    /// \param slices the minors of the tensor to access.
    ///
    /// ```cpp
    /// auto T = rand<float>({10, 20, 3});
    /// std::cout << T[slice(1, 4), slice(2, 4), slice(0, 2)] << std::endl;
    /// ```
    template <convertible_to_slice... SliceTypes>
    const tensor
    operator[](const SliceTypes&... slices) const requires(sizeof...(slices) == N)
    {
        return index_select(slices...);
    }

    /// Returns a slice of a tensor.
    ///
    /// \param slices the minors of the tensor to access.
    template <convertible_to_slice... SliceTypes>
    tensor
    operator[](const SliceTypes&... slices) requires(sizeof...(slices) == N)
    {
        return index_select(slices...);
    }

    /// Returns a slice of a tensor by the dimension 0.
    ///
    /// \param dim position of the tensor minor.
    ///
    /// ```cpp
    /// auto T = rand<float>({4, 3, 4});
    /// std::cout << T[2].sizes() << std::endl;
    /// // out: 3, 4
    /// ```
    auto
    operator[](std::size_t dim) requires(N > 1)
    {
        return at(dim);
    }

    /// Returns a tensor with dimensions transposed. The dimension values should not exceed
    /// the dimensionality of the tensor you transpose.
    ///
    /// \param dims dimensions to transpose
    ///
    /// ```cpp
    /// auto T = rand<float>({10, 4, 8, 128});
    /// std::cout << T.transpose({1, 0, 3, 2}) << std::endl;
    /// ```
    tensor
    transpose(const std::size_t (&&dims)[N]) const requires(N > 0)
    {
        tensor t(_M_data);
#pragma clang loop unroll(full)
        for (std::size_t i = 0; i < N; i++) {
            t.set_size(i, size(dims[i]));
            t.set_stride(i, stride(dims[i]));
            t.set_offset(i, offset(dims[i]));
        }
        return t;
    }

    /// Returns a tensor with dimension transposed, expects 2-D tensor.
    ///
    /// See also \ref tensor::transpose.
    tensor
    t() const requires(N == 2)
    {
        return transpose({1, 0});
    }

    /// Returns a new tensor with an expanded shape of a tensor.
    ///
    /// Insert a new dimension that will appear at the `dim` position in the expanded tensor shape.
    ///
    /// \param dim position in the expanded shapew where the new dimension is placed.
    ///
    /// ```cpp
    /// auto T = tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    /// std::cout << T.expand_dims(0) << std::endl;
    /// // out:
    /// // [[1.0, 2.0, 3.0, 4.0, 5.0]], sizes=(1, 5)
    ///
    /// std::cout << T.expand_dims(1) << std::endl;
    /// // out:
    /// // [[1.0],
    /// //  [2.0],
    /// //  [3.0],
    /// //  [4.0]], sizes=(5, 1)
    /// ```
    ///
    /// See also \ref tensor::view.
    tensor<T, N + 1, Container>
    expand_dims(std::size_t dim) const
    {
        assert(dim <= N);

        int sizes[N + 1];
        sizes[dim] = 1;

        for (std::size_t i = 0; i < dim; i++) {
            sizes[i] = size(i);
        }
        for (std::size_t i = dim; i < N; i++) {
            sizes[i + 1] = size(i);
        }

        return view(std::move(sizes));
    }

    /// Returns a new tensor with the same underlying data container, but of a different shape.
    ///
    ///
    /// The returned tensor must have the same number of elements, but may have a different size.
    /// This method never copies underlying data container, and in cases, when a new shape
    /// disrups contiguity of the data container, the method raises an `std::invalid_argument`
    /// exception.
    ///
    /// Method supports deduction of the dimension size, when value `-1` is specified.
    ///
    /// \tparam M a dimensionality of the new tensor.
    /// \param dims the desired tensor shape.
    ///
    /// ```cpp
    /// auto T = rand<float>({4, 4});
    /// std::cout << T.sizes << std::endl;
    /// // out: 4, 4
    ///
    /// auto Z = T.view({-1, 8}); // the size -1 is deduced from other dimensions.
    /// std::cout << Z.sizes() << std::endl;
    /// // out: 2, 8
    ///
    /// auto Y = T.view({16});
    /// std::cout << Y.sizes() << std::endl;
    /// // out: 16
    /// ```
    template <std::size_t M>
    tensor<T, M, Container>
    view(int (&&dims)[M]) const requires(M > 0)
    {
        const std::span<int, M> sizes(dims, M);
        return view(sizes);
    }

    /// Returns a new tensor with the same underlying data container, but of a different shape.
    ///
    /// See \ref tensor::view.
    template <std::size_t M>
    tensor<T, M, Container>
    view(const std::span<int, M> dims) const requires(M > 0)
    {
        std::size_t view_sizes[M];
        deduce_view_sizes(dims.data(), M, view_sizes);
        return view(std::span<std::size_t, M>(view_sizes));
    }

    /// Returns a new tensor with the same underlying data container, but of a different shape.
    ///
    /// See \ref tensor::view.
    template <std::size_t M>
    tensor<T, M, Container>
    view(const std::span<std::size_t, M> view_sizes) const requires(M > 0)
    {
        std::size_t view_strides[M];
        deduce_view_strides(view_sizes.data(), M, view_strides);

        auto t = tensor<T, M, Container>(view_sizes, _M_data);
        t.set_offset(0, container_offset());
        for (std::size_t dim = 0; dim < M; dim++) {
            t.set_stride(dim, view_strides[dim]);
        }

        return t;
    }

    /// Flattens the tensor by reshaping (creating a view) it into lower-dimensionality tensor.
    ///
    /// The resulting tensor dimensionality should be lesser then the flattenting tensor
    /// dimensionality (M ≤ N). The resulting tensor is always a view of the original tensor data,
    /// therefore method raises an exception if it is not possible to create a view for the tensor.
    ///
    /// ```cpp
    /// auto T = rand<float>({2, 4, 8, 10});
    /// std::cout << T.flatten<2>().sizes() << std::endl;
    /// // out: 64, 10
    /// ```
    ///
    /// See also \ref tensor::expand_dims, \ref tensor::view.
    template <std::size_t M>
    tensor<T, M, Container>
    flatten() const requires(M <= N)
    {
        std::size_t sizes[M]{numel()};
#pragma clang loop unroll(full)
        for (std::size_t i = 1; i <= M - 1; i++) {
            sizes[M - i] = size(N - i);
            sizes[0] /= sizes[M - i];
        }
        return view(std::span<std::size_t, M>(sizes, M));
    }

protected:
    container_pointer _M_data = nullptr;
    accessor_type _M_access;

    /// Make all specialization of the tensor friends to the current specialization.
    template <typename FriendT, std::size_t FriendN, contiguous_container FriendContainer>
    friend class tensor;

    /// Constructs a new tensor with the specified data container and empty accessor.
    ///
    /// After using this constructor, a user SHOULD initialize accessor with appropriate values
    /// denoting sizes, strides, and offsets of the underlying data container.
    tensor(const container_pointer& data)
    : _M_data(data),
      _M_access(N, random_memory_allocator<std::size_t>())
    {}
};


template <typename T, std::size_t N, contiguous_container Container, std::size_t M>
struct change_tensor_dimensions<tensor<T, N, Container>, M> {
    using type = tensor<T, M, Container>;
};


template <
    typename T,
    std::size_t N,
    contiguous_container ContainerIn,
    contiguous_container ContainerOut>
struct change_tensor_container<tensor<T, N, ContainerIn>, ContainerOut> {
    using type = tensor<T, N, ContainerOut>;
};


template <std::size_t N, contiguous_container Container>
tensor(std::size_t (&&)[N], const std::shared_ptr<Container>&)
    -> tensor<typename Container::value_type, N, Container>;


template <typename T> tensor(std::initializer_list<T>) -> tensor<T, 1, random_memory_container<T>>;


template <typename T>
tensor(std::initializer_list<std::initializer_list<T>>) -> tensor<T, 2, random_memory_container<T>>;


template <std::size_t N, immutable_tensor Tensor>
auto
flatten(Tensor tensor)
{
    return tensor.template flatten<N>();
}


template <typename T>
auto
scalar(const T& value)
{
    return tensor<T, 0, scalar_memory_container<T>>(T(value));
}


template <typename T, std::size_t N, allocator_t<T> Allocator>
auto
empty(std::size_t (&&sizes)[N], Allocator alloc)
{
    return tensor<T, N, typename Allocator::container_type>(std::move(sizes), alloc);
}


template <typename T, std::size_t N, hardware_allocator_t<void> Allocator>
auto
empty(std::size_t (&&sizes)[N], Allocator alloc)
{
    auto rebind_alloc = rebind_allocator<T, Allocator>(alloc);
    return empty<T>(std::move(sizes), rebind_alloc);
}


template <typename T, std::size_t N>
auto
empty(std::size_t (&&sizes)[N], const hardware_accelerator& accelerator)
{
    return empty<T>(std::move(sizes), accelerator.get_allocator());
}


template <typename T, std::size_t N> requires(N > 0)
auto
empty(std::size_t (&&sizes)[N])
{
    return empty<T>(std::move(sizes), random_memory_allocator<T>());
}


template <typename T, std::size_t N, std::forward_iterator InputIt> requires(N > 0)
auto
empty(InputIt begin, InputIt end)
{
    return tensor<T, N, random_memory_container<T>>(begin, end);
}


template <typename T, immutable_tensor Tensor, allocator_t<T> Allocator>
auto
empty_like(const Tensor& like, Allocator alloc)
{
    using container_type = Allocator::container_type;

    auto sizes = like.sizes();
    return tensor<T, Tensor::dim(), container_type>(sizes.begin(), sizes.end(), alloc);
}


template <typename T, immutable_tensor Tensor, hardware_allocator_t<void> Allocator>
auto
empty_like(const Tensor& like, Allocator alloc)
{
    auto rebind_alloc = rebind_allocator<T, Allocator>(alloc);
    return empty_like<T>(like, rebind_alloc);
}


template <immutable_tensor Tensor> requires(Tensor::dim() > 0)
auto
empty_like(const Tensor& like)
{
    using value_type = Tensor::value_type;

    auto sizes = like.sizes();
    return empty<value_type, Tensor::dim()>(sizes.begin(), sizes.end());
}


template <typename T, std::size_t N> requires(N > 0)
auto
full(std::size_t (&&sizes)[N], const T& fill_value)
{
    auto t = empty<T>(std::move(sizes));
    std::fill_n(t.data_ptr(), t.numel(), fill_value);
    return t;
}


template <typename T, std::size_t N, hardware_allocator_t<void> Allocator>
auto
full(std::size_t (&&sizes)[N], const T& fill_value, Allocator alloc)
{
    auto t = empty<T>(std::move(sizes), alloc);
    std::fill_n(t.data_ptr(), t.numel(), fill_value);
    return t;
}


template <typename T, std::size_t N> requires(N > 0)
auto
full(std::size_t (&&sizes)[N], const T& fill_value, const hardware_accelerator& accelerator)
{
    auto t = empty<T>(std::move(sizes), accelerator);
    std::fill_n(t.data_ptr(), t.numel(), fill_value);
    return t;
}


template <typename T, std::size_t N> requires(N > 0)
auto
zeros(std::size_t (&&sizes)[N])
{
    return full<T>(std::move(sizes), 0);
}


/// Returns a tensor filled with random numbers from a uniform distribution on the
/// interval [0, 1).
///
/// The shape of the tensor is defined by the variable argument `sizes`.
template <typename T, std::size_t N, allocator_t<T> Allocator = random_memory_allocator<T>>
requires(N > 0 && !std::integral<T>)
auto
rand(std::size_t (&&sizes)[N], Allocator alloc = Allocator())
{
    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_real_distribution<T> distribution(0.0, 1.0);

    auto t = empty<T>(std::move(sizes), alloc);
    std::generate_n(t.data_ptr(), t.numel(), [&]() { return distribution(generator); });
    return t;
}


template <typename T, std::size_t N> requires(N > 0)
auto
rand(std::size_t (&&sizes)[N], hardware_accelerator& accelerator)
{
    using allocator_type = polymorphic_hardware_allocator<void>;
    auto alloc = rebind_allocator<T, allocator_type>(accelerator.get_allocator());

    return rand<T>(std::move(sizes), alloc);
}


template <std::integral T, std::size_t N, allocator_t<T> Allocator = random_memory_allocator<T>>
requires(N > 0 && !std::same_as<T, bool>)
auto
rand(
    std::size_t (&&sizes)[N],
    T a = 0,
    T b = std::numeric_limits<T>::max(),
    Allocator alloc = Allocator()
)
{
    std::random_device rd;
    std::mt19937 generator(rd());
    std::uniform_int_distribution<T> distribution(a, b);

    auto t = empty<T>(std::move(sizes), alloc);
    std::generate_n(t.data_ptr(), t.numel(), [&]() { return distribution(generator); });
    return t;
}


template <
    std::same_as<bool> T,
    std::size_t N,
    allocator_t<T> Allocator = random_memory_allocator<T>>
requires(N > 0)
auto
rand(std::size_t (&&sizes)[N], double p = 0.5, Allocator alloc = Allocator())
{
    std::random_device rd;
    std::mt19937 generator(rd());
    std::bernoulli_distribution distribution(p);

    auto t = empty<T>(std::move(sizes), alloc);
    std::generate_n(t.data_ptr(), t.numel(), [&]() { return distribution(generator); });
    return t;
}


template <typename T, std::size_t N, std::forward_iterator ForwardIt> requires(N > 0)
auto
to_tensor(std::size_t (&&sizes)[N], ForwardIt first, ForwardIt last)
{
    auto t = empty<T>(std::move(sizes));
    auto distance = std::distance(first, last);

    if (std::size_t(distance) != t.numel()) {
        throw std::invalid_argument(std::format(
            "tensor: iterators differences ({}) should be equal to tensor numel ({})", distance,
            t.numel()
        ));
    }

    std::copy(first, last, t.data_ptr());
    return t;
}


template <typename T, std::size_t N, contiguous_container Container>
auto
to_tensor(const tensor<T, N, Container>& t)
{
    auto tt = empty_like(t);
    std::copy_n(t.data_ptr(), t.numel(), tt.data_ptr());
    return tt;
}


template <immutable_tensor Tensor, hardware_allocator_t<void> Allocator>
auto
move(const Tensor& t, Allocator& alloc)
{
    using value_type = typename Tensor::value_type;

    using allocator_type = rebind_allocator<value_type, Allocator>;
    using container_type = allocator_type::container_type;
    using tensor_type = tensor<value_type, Tensor::dim(), container_type>;

    auto allocator = allocator_type(alloc);
    auto container = allocator.allocate(t.data_ptr(), t.numel());
    auto accessor = t.accessor().copy();

    return tensor_type(accessor, container);
}


} //  namespace metalchat
